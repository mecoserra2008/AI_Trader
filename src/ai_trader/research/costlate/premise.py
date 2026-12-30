"""COSTLATE premise D-COSTLATE-P (charter v4 PS-1 / RB-1 / IP-1; before the registration of the five later reads). Reads only
data that exist before 2027: the parents' stored outputs (COSTAUD meas / stats, COSTTRT tables / fit / stats, SWEEP and
EXECCOST frames, PKTAUD er_trades / res_er), flow_3s December days through Lake.read_asof (the code-path check), the lake's
partition listing and file sizes, data/sessions file names and the configs (read only). No 2027 line exists or is read.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name costlate --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costlate.premise freeze|repro|path|feed|power|rehearse|all

freeze  writes the December base (base_dec.json, sha256-pinned in common.BASE_SHA256) from COSTTRT's tables and SWEEP's frame
repro   RB-1: every parent number a read compares against, rebuilt with the parents' own code (exact)
path    the frozen January pass run on December days for three symbols reproduces COSTAUD's taker / peg rows, SWEEP's sweep
        flag and the AUD-ER-MEAS-L unit path; the turnover pass reproduces COSTAUD's turnover table on one day
feed    D-JANFLOW-FEED: the feeds the reads need, the lake prune schedule and the disk
power   counts-only pilot (unit counts from the December base, dispersion from the parents' published SEs and December design
        inputs) and PS-1(d) nulls
rehearse  every read-time function end to end on a December mini-window (a crash test; no statistic value is kept)
all     the synthetic rule checks, the refusal check, the pins, and premise.json (all_pass)
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C
from . import frozen as F

CA_OUT = C.ROOT / "scratchpad" / "costaud" / "out"
CT_OUT = C.ROOT / "scratchpad" / "costtrt" / "out"
CT_DATA = C.ROOT / "data" / "research" / "costtrt"
SW_OUT = C.ROOT / "data" / "research" / "sweep"
PK_OUT = C.ROOT / "data" / "research" / "pktaud"
CA_DATA = C.ROOT / "data" / "research" / "costaud"


def _close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# ============================================================================================ freeze
def freeze() -> dict:
    lo, hi = C.ms(C.BASE_LO), C.ms(C.BASE_HI)
    out = {"programme": C.PROGRAMME, "window": [C.BASE_LO.isoformat(), C.BASE_HI.isoformat()], "sources": {}}
    for kind, f, val in (("taker", "taker.parquet", "slip"), ("peg", "peg.parquet", "cost")):
        p = CT_DATA / f
        out["sources"][f"costtrt/{f}"] = C.sha_file(p)
        d = pl.read_parquet(p).filter((pl.col("t") >= lo) & (pl.col("t") < hi) & pl.col(val).is_not_nan() & pl.col(val).is_not_null())
        u = d.group_by("unit").agg(pl.len().alias("n"), pl.col(val).mean().alias("x"), pl.col("tier").first()).sort("unit")
        ref = d.group_by("tier").agg(pl.col(val).mean().alias("r")).sort("tier")
        out[kind] = {"units": {r["unit"]: {"n": int(r["n"]), "x": float(r["x"]), "tier": int(r["tier"])} for r in u.to_dicts()},
                     "tier_ref": {str(int(r["tier"])): float(r["r"]) for r in ref.to_dicts()}, "rows": d.height}
    p = CT_DATA / "tf.parquet"
    out["sources"]["costtrt/tf.parquet"] = C.sha_file(p)
    tf = pl.read_parquet(p).filter((pl.col("t") >= lo) & (pl.col("t") < hi) & pl.col("slip").is_not_nan() & pl.col("slip").is_not_null())
    g = tf.group_by("symbol").agg(pl.len().alias("n"), pl.col("slip").mean().alias("x")).sort("symbol")
    out["tf"] = {"symbols": {r["symbol"]: {"n": int(r["n"]), "x": float(r["x"])} for r in g.to_dicts()}, "pooled": float(tf["slip"].mean()), "rows": tf.height}
    # SWEEP: EXECCOST's stored peg rows x SWEEP's frame (sweep.data.base_frame), tiered crypto, December decisions
    from ai_trader.research.sweep import data as SD

    for f in ("execcost/peg_flags.parquet", "execcost/pegx.parquet", "sweep/frame.parquet"):
        out["sources"][f] = C.sha_file(C.ROOT / "data" / "research" / f)
    Fr = SD.crypto(SD.base_frame()).filter((pl.col("t") >= lo) & (pl.col("t") < hi))
    days = sorted(int(x) for x in Fr["day"].unique().to_list())
    di = {d: k for k, d in enumerate(days)}
    fl = Fr.filter(pl.col("filled"))
    cf = Fr.filter(pl.col("cost").is_finite())
    syms = sorted(Fr["symbol"].unique().to_list())
    S = {s: [0.0] * len(days) for s in syms}
    N = {s: [0.0] * len(days) for s in syms}
    Cs = {s: [0.0] * len(days) for s in syms}
    Cn = {s: [0.0] * len(days) for s in syms}
    for r in fl.group_by("symbol", "day").agg(pl.col("sw").cast(pl.Float64).sum().alias("s"), pl.len().alias("n")).to_dicts():
        S[r["symbol"]][di[int(r["day"])]] = float(r["s"])
        N[r["symbol"]][di[int(r["day"])]] = float(r["n"])
    for r in cf.group_by("symbol", "day").agg(pl.col("cost").sum().alias("s"), pl.len().alias("n")).to_dicts():
        Cs[r["symbol"]][di[int(r["day"])]] = float(r["s"])
        Cn[r["symbol"]][di[int(r["day"])]] = float(r["n"])
    tier = cf.group_by("symbol").agg(pl.col("tier").mode().sort().first().alias("tier"), pl.col("cost").mean().alias("c"))
    tmap = {r["symbol"]: (int(r["tier"]), float(r["c"])) for r in tier.to_dicts()}
    out["sweep"] = {"days": days, "S": S, "N": N, "Cs": Cs, "Cn": Cn,
                    "symbols": {s: {"fills": int(sum(N[s])), "sweeps": int(sum(S[s])), "tier": tmap.get(s, (-1, None))[0], "cost": tmap.get(s, (-1, None))[1]} for s in syms},
                    "rows": Fr.height}
    txt = json.dumps(C.jsonable(out), indent=1, sort_keys=True)
    C.BASE_FILE.write_text(txt + "\n", encoding="utf-8", newline="\n")
    sha = C.sha_file(C.BASE_FILE)
    summ = {"sha256": sha, "bytes": C.BASE_FILE.stat().st_size, "taker_units": len(out["taker"]["units"]), "peg_units": len(out["peg"]["units"]),
            "taker_units_ge200": sum(1 for v in out["taker"]["units"].values() if v["n"] >= C.MIN_UNIT),
            "peg_units_ge200": sum(1 for v in out["peg"]["units"].values() if v["n"] >= C.MIN_UNIT),
            "tf_symbols_ge200": sum(1 for v in out["tf"]["symbols"].values() if v["n"] >= C.MIN_UNIT),
            "sweep_symbols_ge30": sum(1 for v in out["sweep"]["symbols"].values() if v["fills"] >= C.MIN_FILLS), "sweep_days": len(days)}
    C.save("premise_freeze.json", summ)
    return summ


# ============================================================================================ repro (RB-1)
def repro() -> dict:
    checks, info = {}, {}
    # (a) COSTAUD H-AUD-SLIPT-P: per-tier peg means / Ns and the Part A / B two-way clustered tests, from its stored rows
    from ai_trader.research.costaud import stats as CS

    pub = json.loads((CA_OUT / "stats_results.json").read_text(encoding="utf-8"))["H-AUD-SLIPT-P"]
    T = CS.taker()
    got = CS.slipt_p(T)
    del T
    a_ok = True
    for name in C.TIER_NAMES:
        g, p = got["desc"][name], pub["desc"][name]
        ok = g["n"] == p["n"] and _close(g["mean_cost"], p["mean_cost"]) and _close(g["fill_15m"], p["fill_15m"])
        a_ok &= ok
        info.setdefault("costaud_peg", {})[name] = {"n": g["n"], "mean": g["mean_cost"], "published": p["mean_cost"], "equal": ok}
        checks[f"COSTAUD peg tier {name}: N and mean {round(p['mean_cost'], 2)} rebuilt (exact)"] = ok
        checks[f"PEG_REF[{name}] = COSTAUD's rounded tier mean"] = abs(round(g["mean_cost"], 2) - C.PEG_REF[name]) < 1e-9
    for name in ("mid", "illiquid"):
        for prt in ("A", "B"):
            g, p = got["tests"][name][prt], pub["tests"][name][prt]
            checks[f"COSTAUD H-AUD-SLIPT-P {name} part {prt} mean / se / p rebuilt"] = all(_close(g[k], p[k]) for k in ("mean", "se", "p_gt")) and g["df"] == p["df"]
    for prt in ("A", "B"):
        g, p = got["desc"]["liquid"]["tests_vs_1.3"][prt], pub["desc"]["liquid"]["tests_vs_1.3"][prt]
        checks[f"COSTAUD liquid vs 1.3 part {prt} rebuilt"] = all(_close(g[k], p[k]) for k in ("mean", "se", "p_gt")) and g["df"] == p["df"]
    info["costaud_part_B_tests"] = {"liquid": got["desc"]["liquid"]["tests_vs_1.3"]["B"], "mid": got["tests"]["mid"]["B"], "illiquid": got["tests"]["illiquid"]["B"]}
    C.save("premise_repro_partial.json", {"checks": checks, "info": info})
    # (b) COSTTRT H-TRT-TAKSLIP / H-TRT-PEGCOST: rho and the forecast MAE arm with COSTTRT's own code, units and seeds
    from ai_trader.research.costtrt import stats as TS

    ctp = json.loads((CT_OUT / "stats_results.json").read_text(encoding="utf-8"))
    fitA = json.loads((CT_OUT / "fit_A.json").read_text(encoding="utf-8"))
    base = json.loads(C.BASE_FILE.read_text(encoding="utf-8"))
    for trait, kind in (("TAKSLIP", "taker"), ("PEGCOST", "peg")):
        units = fitA[trait]["units"]
        A = TS._part(trait, "mean", "A", units)
        B = TS._part(trait, "mean", "B", units)
        r = TS.persistence(trait, A, B, units, True, "mean")
        p = ctp[trait]
        ok = _close(r["rho"], p["rho"]) and all(_close(r["forecast_mae"][k], p["forecast_mae"][k]) for k in ("ratio", "ratio_p5", "ratio_p95", "p_ratio_ge_1"))
        ok &= r["desc"]["B"]["obs"] == p["desc"]["B"]["obs"] and _close(r["desc"]["B"]["median_unit"], p["desc"]["B"]["median_unit"])
        checks[f"COSTTRT {trait}: rho {p['rho']:.3f} and MAE ratio {p['forecast_mae']['ratio']:.3f} rebuilt (exact)"] = ok
        bx = np.array([base[kind]["units"][u]["x"] if u in base[kind]["units"] else np.nan for u in units])
        cons = np.allclose(bx, B["x"], rtol=0, atol=1e-9, equal_nan=False)
        refc = all(_close(base[kind]["tier_ref"][str(k)], B["ref"][k]) for k in (0, 1, 2))
        checks[f"base_dec {kind}: December unit means equal COSTTRT's Part B values on its {len(units)} units"] = bool(cons)
        checks[f"base_dec {kind}: December tier references equal COSTTRT's Part B tier values"] = bool(refc)
        info[f"costtrt_{trait}"] = {"rho": r["rho"], "mae": r["forecast_mae"], "desc": r["desc"], "tier_ref_B": list(map(float, B["ref"]))}
    C.save("premise_repro_partial.json", {"checks": checks, "info": info})
    # (c) SWEEP TRT-SWEEP-SHARE: rho 0.875 / partial 0.806 with SWEEP's own run.trt on its stored frame (exact)
    from ai_trader.research.sweep import data as SD
    from ai_trader.research.sweep import run as SR

    sp = json.loads((SW_OUT / "res_trt.json").read_text(encoding="utf-8"))
    r = SR.trt(SD.base_frame())
    ok = _close(r["primary"]["rho"], sp["primary"]["rho"]) and _close(r["primary"]["partial"], sp["primary"]["partial"]) and r["primary"]["n"] == sp["primary"]["n"]
    ok &= all(_close(r["primary"][w]["p10"], sp["primary"][w]["p10"]) for w in ("partial_unit", "partial_day"))
    checks["SWEEP TRT-SWEEP-SHARE: rho 0.875 / partial 0.806 and both p10 rebuilt (exact)"] = ok
    info["sweep_trt"] = {k: r["primary"][k] for k in ("n", "rho", "partial")} | {"partial_unit": r["primary"]["partial_unit"], "partial_day": r["primary"]["partial_day"]}
    bs = base["sweep"]
    Fr = SD.crypto(SD.base_frame())
    fl = Fr.filter(pl.col("filled") & (pl.col("t") >= C.ms(C.BASE_LO)) & (pl.col("t") < C.ms(C.BASE_HI)))
    per = {x["symbol"]: (x["n"], x["s"]) for x in fl.group_by("symbol").agg(pl.len().alias("n"), pl.col("sw").cast(pl.Int64).sum().alias("s")).to_dicts()}
    checks["base_dec sweep: December fills / sweeps per symbol equal SWEEP's frame"] = all(per.get(s, (0, 0)) == (v["fills"], v["sweeps"]) for s, v in bs["symbols"].items())
    del Fr, fl
    # (d) PKTAUD AUD-ER-MEAS: the four cells' mean delta and TOST p with PKTAUD's own code on its stored trades (exact)
    from ai_trader.research.pktaud import common as PC
    from ai_trader.research.pktaud import ermeas as PE

    pe = json.loads((PK_OUT / "res_er.json").read_text(encoding="utf-8"))
    d = PE.price(pl.read_parquet(PK_OUT / "er_trades.parquet"))
    cells_ok, cells = True, {}
    for s in ("A", "B"):
        for g in ("IS", "HO"):
            x = d.filter((pl.col("spec") == s) & (pl.col("seg") == g))
            t = PC.tost(x["delta"].to_numpy(), x["week"].to_numpy(), PC.ER_MARGIN, seed=PC.SEED + (0 if s == "A" else 10) + (0 if g == "IS" else 1))
            p = pe["cells"][f"{s}|{g}"]
            ok = _close(t["mean"], p["mean"]) and _close(t["p"], p["p"]) and t["n"] == p["n"] and _close(t["lo5"], p["lo5"])
            cells_ok &= ok
            cells[f"{s}|{g}"] = {"n": t["n"], "mean": t["mean"], "p": t["p"], "se_cr1": t["se_cr1"], "boot_sd": t["boot_sd"], "G": t["G"]}
    checks["PKTAUD AUD-ER-MEAS: the four cells' mean delta, TOST p and bands rebuilt (exact)"] = cells_ok
    info["pktaud_er_cells"] = cells
    checks["engine costs = pktaud.common.ENGINE"] = C.ENGINE == PC.ENGINE
    checks["ER margin = pktaud.common.ER_MARGIN"] = C.ER_MARGIN == PC.ER_MARGIN
    from ai_trader.agent import trend_sleeves as TSL

    checks["frozen UNIVERSE_L = trend_sleeves.UNIVERSE_L"] = tuple(TSL.UNIVERSE_L) == F.UNIVERSE_L
    live = TSL._costs()
    info["trend_sleeves_costs_from_config"] = live
    checks["engine costs = config/risk.yaml costs and paper_entry.slip_bps now (trend_sleeves._costs)"] = live == C.ENGINE
    out = {"checks": {k: bool(v) for k, v in checks.items()}, "info": info, "all_pass": all(checks.values())}
    C.save("premise_repro.json", out)
    return out


# ============================================================================================ path (code-path reproduction)
PATH_SYMS = ("BTCUSDT", "LINKUSDT", "GRAMUSDT")
PATH_WARM = datetime(2026, 12, 9, tzinfo=UTC)
PATH_LO = datetime(2026, 12, 10, tzinfo=UTC)
PATH_HI = datetime(2026, 12, 12, tzinfo=UTC)
PATH_TAIL = datetime(2026, 12, 12, 1, 0, tzinfo=UTC)
PATH_TURN_DAY = datetime(2026, 12, 11, tzinfo=UTC)


def path() -> dict:
    from ai_trader.research.costaud import common as CC

    checks, info = {}, {}
    as_of = CC.AS_OF
    lks = F.lakes()
    # (e1) the turnover pass on one December day equals COSTAUD's turnover table (n, turnover, cov_ok, rank)
    tt = F.turnover_table(as_of, [PATH_TURN_DAY], lks)
    ca = pl.read_parquet(CA_DATA / "turnover.parquet").filter(pl.col("day") == PATH_TURN_DAY.date().isoformat())
    j = ca.join(tt, on=["symbol", "day"], how="full", suffix="_n", coalesce=True)
    eq_n = int((j["n"] == j["n_n"]).sum())
    eq_tv = int(((j["turnover"] - j["turnover_n"]).abs() <= 1e-6 * j["turnover"].abs().clip(lower_bound=1.0)).sum())
    eq_rk = int(((j["rank"] == j["rank_n"]) | (j["rank"].is_null() & j["rank_n"].is_null())).sum())
    info["turnover_day"] = {"day": PATH_TURN_DAY.date().isoformat(), "symbols_costaud": ca.height, "symbols_pass": tt.height, "n_equal": eq_n, "turnover_equal": eq_tv, "rank_equal": eq_rk}
    checks["turnover pass = COSTAUD's turnover table on 2026-12-11 (every symbol: n, turnover, rank)"] = ca.height == tt.height == eq_n == eq_tv == eq_rk
    # (e2) the January pass on 2026-12-10 .. 12-11 for three symbols, with COSTAUD's turnover table and the lake instruments
    inst = F.instruments(as_of)
    turn = pl.read_parquet(CA_DATA / "turnover.parquet")
    # one unit per symbol at a 4h close (the AUD-ER-MEAS-L unit path)
    units = {s: [{"uid": f"P|{s}|{side}", "t": C.ms(datetime(2026, 12, 10, 12, tzinfo=UTC)), "side": side, "entry_type": "pegged_limit"} for side in (1, -1)] for s in PATH_SYMS}
    r = F.run_pass(as_of, PATH_WARM, PATH_LO, PATH_HI, PATH_TAIL, list(PATH_SYMS), turn, units, lks, inst)
    D, P, U = r["D"], r["P"], r["U"]
    info["pass_info"] = r["info"]
    lo, hi = C.ms(PATH_LO), C.ms(PATH_HI)
    for s in PATH_SYMS:
        T0 = pl.read_parquet(CA_DATA / "meas" / "full" / "taker" / f"{s}.parquet").filter((pl.col("t") >= lo) & (pl.col("t") < hi))
        d = D.filter(pl.col("symbol") == s)
        jt = T0.select("t", "tier", "slip").join(d.select("t", pl.col("tier").alias("tier_n"), pl.col("slip").alias("slip_n")), on="t", how="full", coalesce=True)
        same_t = T0.height == d.height == jt.height
        tier_eq = bool((jt["tier"] == jt["tier_n"]).all()) if same_t else False
        sl = jt.filter(pl.col("slip").is_not_nan() | pl.col("slip_n").is_not_nan())
        slip_eq = bool(((sl["slip"] - sl["slip_n"]).abs() <= 1e-9).all()) and sl["slip"].is_nan().sum() == sl["slip_n"].is_nan().sum() if same_t else False
        P0 = pl.read_parquet(CA_DATA / "meas" / "full" / "peg" / f"{s}.parquet")
        P0 = P0.join(T0.select("i", "t"), on="i", how="inner")
        p = P.filter(pl.col("symbol") == s)
        jp = P0.select("t", "side", "filled", "cost").join(p.select("t", "side", pl.col("filled").alias("filled_n"), pl.col("cost").alias("cost_n"), "sw", "f", "i"), on=["t", "side"], how="full", coalesce=True)
        same_p = P0.height == p.height == jp.height
        cost_eq = bool((((jp["cost"] - jp["cost_n"]).abs() <= 1e-9) | (jp["cost"].is_nan() & jp["cost_n"].is_nan())).all()) and bool((jp["filled"] == jp["filled_n"]).all()) if same_p else False
        # SWEEP's flag on the same rows (frame keyed by COSTAUD's grid index i from 2026-11-07; t = DAY0 + 3 s (i + 1))
        fr = pl.read_parquet(SW_OUT / "frame.parquet", columns=["symbol", "i", "side", "sw"]).filter(pl.col("symbol") == s)
        fr = fr.with_columns((C.ms(CC.DAY0) + C.S3 * (pl.col("i") + 1)).alias("t")).filter((pl.col("t") >= lo + C.H1) & (pl.col("t") < hi))
        js = fr.select("t", "side", pl.col("sw").alias("sw0")).join(jp.select("t", "side", "sw"), on=["t", "side"], how="inner")
        sw_eq = js.height == fr.height and bool((js["sw0"] == js["sw"]).all())
        info[f"path_{s}"] = {"taker_rows": [T0.height, d.height], "peg_rows": [P0.height, p.height], "sweep_rows_compared": js.height, "sweep_rows_frame": fr.height,
                             "sweeps": int(js["sw"].sum()) if js.height else 0, "tiers": d["tier"].value_counts().to_dicts() if d.height else []}
        checks[f"{s}: taker decisions, tiers and two-sided slip = COSTAUD's rows (exact)"] = bool(same_t and tier_eq and slip_eq)
        checks[f"{s}: peg rows (filled, cost) = COSTAUD's rows (exact)"] = bool(same_p and cost_eq)
        checks[f"{s}: sweep flag = SWEEP's frame after the first hour (exact)"] = bool(sw_eq and js.height > 0)
        # unit path: the 12:00 decision's peg per side equals COSTAUD's peg row (filled rows exact; chase rows within 0.2 bp: q 50 vs the tier cap)
        t12 = C.ms(datetime(2026, 12, 10, 12, tzinfo=UTC))
        for side in (1, -1):
            u = U.filter(pl.col("uid") == f"P|{s}|{side}")
            row = jp.filter((pl.col("t") == t12) & (pl.col("side") == side))
            if u.height == 1 and row.height == 1:
                tol = 1e-9 if bool(row["filled"][0]) else 0.2
                checks[f"{s} unit path side {side}: peg at the 12:00 close = COSTAUD's row"] = abs(float(u["peg"][0]) - float(row["cost"][0])) <= tol
            else:
                checks[f"{s} unit path side {side}: peg at the 12:00 close = COSTAUD's row"] = False
    # (e3) lake instruments: Lake.read_asof keeps the latest revision per symbol, so the pass uses the snapshot known at the read
    # time for every candle (a static attribute; EXECCOST's later read does the same). Compared with MICRO's PIT history
    # (COSTAUD's source) at the checked time, and the number of tick / type changes in that history (Nov 7 .. Dec 28).
    mi = pl.read_parquet(C.ROOT / "data" / "research" / "micro" / "instruments.parquet").filter(pl.col("category") == "linear")
    tk_eq = True
    for s in PATH_SYMS:
        a = inst.filter(pl.col("symbol") == s).tail(1)
        b = mi.filter((pl.col("symbol") == s) & (pl.col("known_ts").dt.epoch("ms") <= lo)).sort("known_ts").tail(1)
        tk_eq &= a.height == 1 and b.height == 1 and float(a["tick_size"][0]) == float(b["tick_size"][0]) and (a["symbol_type"][0] or "") == (b["symbol_type"][0] or "")
    checks["lake instruments snapshot = MICRO's PIT instruments (tick, type) for the checked symbols"] = bool(tk_eq)
    ch = (mi.sort("symbol", "known_ts").with_columns(pl.col("symbol_type").fill_null(""))
          .with_columns((pl.col("tick_size") != pl.col("tick_size").shift(1).over("symbol")).alias("dt"),
                        (pl.col("symbol_type") != pl.col("symbol_type").shift(1).over("symbol")).alias("dy")))
    info["instrument_history"] = {"rows_per_symbol_in_lake_read": int(inst.group_by("symbol").len()["len"].max()), "micro_symbols": int(mi["symbol"].n_unique()),
                                  "tick_changes_nov7_dec28": int(ch["dt"].fill_null(False).sum()), "type_changes_nov7_dec28": int(ch["dy"].fill_null(False).sum()),
                                  "symbols_with_tick_change": sorted(ch.filter(pl.col("dt").fill_null(False))["symbol"].unique().to_list())}
    out = {"checks": {k: bool(v) for k, v in checks.items()}, "info": info, "all_pass": all(checks.values())}
    C.save("premise_path.json", out)
    return out


# ============================================================================================ D-JANFLOW-FEED
def _dir_bytes(p) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def prune_schedule(sizes: dict[str, int], other_bytes: int, growth: float, budget: float, min_days: int, start: date, horizon: int = 200,
                   roll_lag: int = 2) -> dict:
    """Simulate storage.flow.maintain oldest-first pruning: each day d the lake grows by `growth` (a new flow_3s day of size
    `growth` minus nothing else); while total > budget, prune the oldest flow_3s day older than d - min_days that has been
    rolled up (taken as d - roll_lag). Returns the first prune date and the date each January day is pruned."""
    days = dict(sorted(sizes.items()))
    total = other_bytes + sum(days.values())
    first, pruned = None, {}
    d = start
    for _ in range(horizon):
        d = d + timedelta(days=1)
        nd = (d - timedelta(days=1)).isoformat()
        if nd not in days:
            days[nd] = int(growth)
            total += int(growth)
        min_keep = d - timedelta(days=min_days)
        for k in sorted(days):
            if total <= budget:
                break
            kd = date.fromisoformat(k)
            if kd >= min_keep or kd > d - timedelta(days=roll_lag):
                continue
            total -= days.pop(k)
            pruned[k] = d.isoformat()
            first = first or d.isoformat()
    return {"first_prune": first, "pruned": pruned, "end_total_gb": total / 1e9}


def feed() -> dict:
    import yaml

    now = time.time()
    t_now = datetime.now(UTC)
    lake = C.ROOT / "data" / "lake"
    res = {"id": "D-JANFLOW-FEED", "as_of": t_now.isoformat()}
    st = yaml.safe_load((C.ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    sto = st.get("storage", {})
    streams = [s for s in st["flow"]["streams"] if s.get("category") == "linear"]
    cfg_syms = sorted({x for s in streams for x in s["symbols"]})
    res["config"] = {"budget_gb": sto.get("budget_gb"), "flow_3s_min_days": sto.get("flow_3s_min_days"), "prunable": sto.get("prunable"),
                     "linear_stream_symbols": len(cfg_syms), "universe_L_all_collected": all(s in cfg_syms for s in F.UNIVERSE_L)}
    feeds = {}
    for cat in ("linear", "spot"):
        root = lake / "flow_3s" / "venue=bybit" / f"category={cat}"
        ds = sorted(root.glob("date=*"))
        sizes = {d.name[5:]: _dir_bytes(d) for d in ds}
        last = max((f.stat().st_mtime for f in ds[-1].rglob("*") if f.is_file()), default=0) if ds else 0
        files_today = sum(1 for _ in ds[-1].glob("*.parquet")) if ds else 0
        ar = sorted((C.ROOT / "data" / "archive" / "flow_3s" / "venue=bybit" / f"category={cat}").glob("date=*"))
        feeds[f"flow_3s_{cat}"] = {"lake_first": ds[0].name[5:] if ds else None, "lake_last": ds[-1].name[5:] if ds else None, "lake_days": len(ds),
                                   "minutes_since_last_write": (now - last) / 60, "files_in_last_partition": files_today, "bytes_by_day_last10": dict(list(sizes.items())[-10:]),
                                   "archive_first": ar[0].name[5:] if ar else None, "archive_last": ar[-1].name[5:] if ar else None, "archive_days": len(ar)}
    # symbols written in the current (hot) linear partition vs the configured linear streams; candles of the last full day
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit = '400MB'")
    con.execute("SET threads = 1")
    root = lake / "flow_3s" / "venue=bybit" / "category=linear"
    ds = sorted(root.glob("date=*"))
    hot = ds[-1]
    syms_hot = [r[0] for r in con.execute(f"SELECT DISTINCT symbol FROM read_parquet('{hot.as_posix()}/*.parquet', union_by_name = true)").fetchall()]
    full = ds[-2]
    cnt = dict(con.execute(f"SELECT symbol, count(DISTINCT event_ts) FROM read_parquet('{full.as_posix()}/*.parquet', union_by_name = true) GROUP BY symbol").fetchall())
    covL = [cnt.get(s, 0) / 28_800 for s in F.UNIVERSE_L]
    cov_all = np.array([cnt.get(s, 0) / 28_800 for s in cfg_syms])
    feeds["linear_symbols"] = {"hot_partition": hot.name[5:], "symbols_written_hot": len(syms_hot), "configured": len(cfg_syms),
                               "configured_missing_hot": sorted(set(cfg_syms) - set(syms_hot))[:30],
                               "last_full_day": full.name[5:], "universe_L_median_coverage": float(np.median(covL)), "universe_L_min_coverage": float(np.min(covL)),
                               "configured_share_ge90": float((cov_all >= 0.9).mean()), "configured_median_coverage": float(np.median(cov_all)),
                               "would_count_as_covered": bool(np.median([cnt.get(s, 0) for s in F.UNIVERSE_L]) >= C.COVER_DAY_MIN)}
    # rollup (daily maintain) and the other inputs the reads use
    f1 = sorted((lake / "flow_1m" / "venue=bybit" / "category=linear").glob("date=*"))
    feeds["flow_1m_rollup"] = {"last": f1[-1].name[5:] if f1 else None, "days": len(f1)}
    for name, glob_, extra in (("instruments", "instruments/**/*.parquet", "AND category = 'linear'"),
                               ("bars_universe_L_1h", "bars/venue=bybit/**/*.parquet", "AND freq = '1h' AND price_type = 'last' AND symbol IN (" + ",".join(f"'{s}'" for s in F.UNIVERSE_L) + ")"),
                               ("bars_universe_L_4h", "bars/venue=bybit/**/*.parquet", "AND freq = '4h' AND price_type = 'last' AND symbol IN (" + ",".join(f"'{s}'" for s in F.UNIVERSE_L) + ")")):
        try:
            r = con.execute(f"SELECT max(known_ts), count(DISTINCT symbol), count(*) FROM read_parquet('{(lake).as_posix()}/{glob_}', hive_partitioning = true, union_by_name = true) "
                            f"WHERE known_ts >= now() - INTERVAL 3 DAY {extra}").fetchone()
            feeds[name] = {"last_known_ts": str(r[0]), "symbols_3d": int(r[1]), "rows_3d": int(r[2]), "hours_since": (now - r[0].timestamp()) / 3600 if r[0] is not None else None}
        except Exception as e:  # noqa: BLE001 - reported
            feeds[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    con.close()
    ss = sorted((C.ROOT / "data" / "sessions").glob("S2026*"))
    days7 = [(t_now - timedelta(days=i)).strftime("%Y%m%d") for i in range(1, 8)]
    feeds["sessions"] = {"newest": ss[-1].name if ss else None, "hours_since_newest": (now - ss[-1].stat().st_mtime) / 3600 if ss else None,
                         "per_day_last7": {d: sum(1 for p in ss if p.name[1:9] == d) for d in days7},
                         "with_candidates_last7": sum(1 for p in ss if p.name[1:9] in days7 and (p / "candidates.json").is_file())}
    # parent inputs present (the frozen base and the code the reads import)
    feeds["parent_inputs"] = {"base_dec.json": C.BASE_FILE.is_file(), "costaud_turnover": (CA_DATA / "turnover.parquet").is_file(),
                              "costtrt_tables": all((CT_DATA / f).is_file() for f in ("taker.parquet", "peg.parquet", "tf.parquet")),
                              "sweep_frame": (SW_OUT / "frame.parquet").is_file(), "pktaud_er_trades": (PK_OUT / "er_trades.parquet").is_file()}
    res["feeds"] = feeds
    # the lake budget and the prune schedule (storage.flow.maintain: oldest rolled-up flow_3s day first, never younger than min_days)
    lin = lake / "flow_3s" / "venue=bybit" / "category=linear"
    spo = lake / "flow_3s" / "venue=bybit" / "category=spot"
    sz = {}
    for root in (lin, spo):
        for d in root.glob("date=*"):
            sz[d.name[5:]] = sz.get(d.name[5:], 0) + _dir_bytes(d)
    flow3s_total = sum(sz.values())
    lake_total = _dir_bytes(lake)
    other = lake_total - flow3s_total
    cold = sorted(sz)[:-1]
    full_days = [k for k in cold if k >= "2026-12-14"]
    g_flow = float(np.median([sz[k] for k in full_days[-7:]])) if full_days else 0.0
    # other tables' growth: bytes of files modified per day over the last 7 days outside flow_3s
    by_day = {}
    for f in lake.rglob("*"):
        if f.is_file() and "flow_3s" not in f.parts:
            k = datetime.fromtimestamp(f.stat().st_mtime, UTC).date().isoformat()
            by_day[k] = by_day.get(k, 0) + f.stat().st_size
    d7 = [(t_now.date() - timedelta(days=i)).isoformat() for i in range(1, 8)]
    g_other = float(np.median([by_day.get(k, 0) for k in d7]))
    budget = float(sto["budget_gb"]) * 1e9
    sched = prune_schedule({k: sz[k] for k in sz if k != sorted(sz)[-1]}, other + sz[sorted(sz)[-1]], g_flow + g_other, budget, int(sto["flow_3s_min_days"]), t_now.date())
    jan = {k: v for k, v in sched["pruned"].items() if k.startswith("2027-01")}
    res["lake"] = {"total_gb": lake_total / 1e9, "flow_3s_gb": flow3s_total / 1e9, "other_gb": other / 1e9, "budget_gb": budget / 1e9,
                   "growth_flow3s_gb_per_day_med7": g_flow / 1e9, "growth_other_gb_per_day_med7": g_other / 1e9,
                   "first_prune_projected": sched["first_prune"], "first_prune_removes": min(sched["pruned"]) if sched["pruned"] else None,
                   "first_january_day_pruned_on": min(jan.values()) if jan else None, "january_days_pruned_within_horizon": len(jan),
                   "dec_31_pruned_on": sched["pruned"].get("2026-12-31"), "rule": "storage.flow.maintain prunes the OLDEST rolled-up flow_3s day first, never one younger than flow_3s_min_days, only while the lake exceeds storage.budget_gb"}
    # the disk (C:) and the 20 GB floor; the flow collector has no free-space guard
    du = shutil.disk_usage(C.ROOT)
    floor = 20e9
    gday = g_flow + g_other + 0.1e9
    dtf = (du.free - floor) / gday if gday > 0 else None
    res["disk"] = {"free_gb": du.free / 1e9, "floor_gb": 20.0, "growth_gb_per_day_incl_gx_0.1": gday / 1e9, "days_to_floor": dtf,
                   "floor_date": (t_now + timedelta(days=dtf)).date().isoformat() if dtf is not None and dtf >= 0 else "already below",
                   "disk_full_date_at_this_rate": (t_now + timedelta(days=du.free / gday)).date().isoformat() if gday > 0 else None,
                   "archive_gb": _dir_bytes(C.ROOT / "data" / "archive") / 1e9}
    # verdict of the premise check
    lin_live = feeds["flow_3s_linear"]["minutes_since_last_write"] < 30
    jan_safe = res["lake"]["first_january_day_pruned_on"] is None or res["lake"]["first_january_day_pruned_on"] > "2027-02-09"
    disk_ok = isinstance(res["disk"]["floor_date"], str) and res["disk"]["floor_date"] > "2027-02-01"
    res["linear_flow_live"] = bool(lin_live)
    res["january_kept_through_reads_under_current_budget"] = bool(jan_safe)
    res["disk_floor_after_january"] = bool(disk_ok)
    res["premise"] = "confirmed" if (lin_live and jan_safe and disk_ok) else "moved"
    res["user_decisions"] = [
        "keep January 2027 flow_3s linear (2026-12-31 .. 2027-02-01) in the lake through the reads (2027-02-03 .. 02-09), or extract it to data/archive/flow_3s (scripts/ops/archive_flow3s.py copy) before any prune reaches it",
        "the disk path (data gap 1): C: reaches the 20 GB floor before January ends; the flow collector has no free-space guard, so a full disk would cut January's tape",
        "a lower storage.budget_gb (proposal b of DATAOPS) moves the first prune earlier but still prunes oldest-first (Nov-Dec before January)"]
    C.save("premise_feed.json", res)
    return res


# ============================================================================================ power (counts only) and nulls
def power() -> dict:
    base = json.loads(C.BASE_FILE.read_text(encoding="utf-8"))
    rp = C.load("premise_repro.json")["info"]
    out = {}
    scale = (24 / 31) ** 0.5            # COSTAUD / COSTTRT Part B carried 24 tiered days; January has up to 31
    # AUD-SLIPT-P-L: per tier P(p_gt < 0.05 and |m - ref| <= 1) at the December mean (and at ref + 0.5 / ref - 0.5)
    sl = {}
    tot = {}
    for name in C.TIER_NAMES:
        b = rp["costaud_part_B_tests"][name]
        se = b["se"] * scale
        df = b["df"]
        sl[name] = {"dec_mean": b["mean"], "dec_se": b["se"], "dec_df": df, "dec_clusters": [b.get("G1"), b.get("G2")], "jan_se": se,
                    "power_at_dec_mean": C.power_slipt(b["mean"], se, df, C.PEG_REF[name]),
                    "power_at_ref_plus_0.5": C.power_slipt(C.PEG_REF[name] + 0.5, se, df, C.PEG_REF[name]),
                    "power_at_ref_minus_0.3": C.power_slipt(C.PEG_REF[name] - 0.3, se, df, C.PEG_REF[name])}
    for k in ("power_at_dec_mean", "power_at_ref_plus_0.5", "power_at_ref_minus_0.3"):
        tot[k] = float(np.prod([sl[n][k] for n in C.TIER_NAMES]))
    out["AUD-SLIPT-P-L"] = {"tiers": sl, "joint": tot, "note": "every tier must pass; the liquid tier (12 symbols in December, df 11) carries the risk"}
    # OSA-*-L: ratio SE from COSTTRT's unit bootstrap band scaled by the unit count
    for hid, kind, trait in (("OSA-TAKSLIP-L", "taker", "TAKSLIP"), ("OSA-PEGCOST-L", "peg", "PEGCOST")):
        m = rp[f"costtrt_{trait}"]["mae"]
        se0 = (m["ratio_p95"] - m["ratio_p5"]) / (2 * 1.6449)
        n_dec = sum(1 for v in base[kind]["units"].values() if v["n"] >= C.MIN_UNIT)
        n_exp = int(round(n_dec * 0.85))           # units that keep their tier and >= 200 observations in January (COSTTRT kept 60 of ~70)
        se = se0 * (m["n"] / max(n_exp, 1)) ** 0.5
        out[hid] = {"december_units_ge200": n_dec, "expected_units": n_exp, "costtrt_ratio": m["ratio"], "costtrt_n": m["n"], "ratio_se": se,
                    "power_at_costtrt_ratio": C.power_ratio(m["ratio"], se), "power_at_0.65": C.power_ratio(0.65, se), "power_at_0.75": C.power_ratio(0.75, se)}
    # TRT-SWEEP-SHARE-L: units = December symbols with >= 30 fills (all of them expected to keep >= 30 fills in January)
    n_sw = sum(1 for v in base["sweep"]["symbols"].values() if v["fills"] >= C.MIN_FILLS)
    out["TRT-SWEEP-SHARE-L"] = {"december_symbols_ge30_fills": n_sw, "power_at_parent_partial_0.806": C.power_partial(0.806, n_sw),
                                "power_at_0.7": C.power_partial(0.7, n_sw), "power_at_0.6": C.power_partial(0.6, n_sw), "power_at_0.5": C.power_partial(0.5, n_sw)}
    # AUD-ER-MEAS-L: unit counts in December (trend entries Dec 1-28 from PKTAUD's stream; gated candidates in December sessions)
    er = pl.read_parquet(PK_OUT / "er_trades.parquet")
    lo, hi = C.ms(C.BASE_LO), C.ms(C.BASE_HI)
    n_tr = er.filter((pl.col("entry_ms") >= lo) & (pl.col("entry_ms") < hi)).height
    n_tr_months = er.filter(pl.col("seg") == "HO").height / 6.0
    cand = F.candidate_units(C.BASE_LO, C.BASE_HI)
    n_ca = len(cand)
    # dispersion of the entry-time delta (design inputs, no January data): the December side-level peg cost of the universe-L
    # perps (COSTAUD's stored rows, tiered), their December mean taker slips (the frozen base) and each cell's sizing distance
    # D = |e - s| / e + the engine legs (trend: PKTAUD's HO stream entries; candidates: December gated candidates)
    pegs, slips = [], []
    for s_ in F.UNIVERSE_L:
        fp = CA_DATA / "meas" / "full" / "peg" / f"{s_}.parquet"
        ft = CA_DATA / "meas" / "full" / "taker" / f"{s_}.parquet"
        if not (fp.is_file() and ft.is_file()):
            continue
        T0 = pl.read_parquet(ft, columns=["i", "t", "tier"]).filter((pl.col("t") >= lo) & (pl.col("t") < hi) & (pl.col("tier") >= 0))
        P0 = pl.read_parquet(fp, columns=["i", "side", "cost"]).join(T0, on="i", how="inner").filter(pl.col("cost").is_not_nan())
        pegs.append(P0["cost"].to_numpy())
    pg = np.concatenate(pegs) if pegs else np.array([np.nan])
    for u, v in base["taker"]["units"].items():
        if u.split("|")[0] in F.UNIVERSE_L and v["n"] >= C.MIN_UNIT:
            slips.append(v["x"])
    sl_ = np.array(slips) if slips else np.array([np.nan])
    leg_eng = C.ENGINE["maker"] + C.ENGINE["peg_slip"] + C.ENGINE["taker"] + C.ENGINE["slip"]
    ho = er.filter(pl.col("seg") == "HO")
    D_tr = (((ho["entry"] - ho["stop"]).abs() / ho["entry"]) * 1e4 + leg_eng).to_numpy()
    D_ca = np.array([abs(c["entry"] - c["stop"]) / c["entry"] * 1e4 + leg_eng for c in cand]) if cand else np.array([np.nan])
    m_leg = float(np.mean(pg) - C.ENGINE["peg_slip"] + np.mean(sl_) - C.ENGINE["slip"])
    sd_leg = float(np.sqrt(np.var(pg) + np.var(sl_)))
    er_out = {"trend_entries_dec_1_28": n_tr, "trend_entries_per_month_HO": n_tr_months, "gated_candidates_dec_1_28": n_ca,
              "gated_candidates_by_type": {t: sum(1 for c in cand if c["entry_type"] == t) for t in ("pegged_limit", "market")},
              "gated_candidates_by_sleeve": {k: sum(1 for c in cand if c["spec"] == k) for k in sorted({str(c["spec"]) for c in cand})},
              "gated_candidate_days": len({int(c["t"]) // C.DAY for c in cand}),
              "universe_L_dec_peg_side_rows": int(len(pg)), "universe_L_dec_peg_mean_bp": float(np.mean(pg)), "universe_L_dec_peg_sd_bp": float(np.std(pg)),
              "universe_L_dec_slip_mean_bp": float(np.mean(sl_)), "expected_leg_shift_bp": m_leg, "leg_sd_bp": sd_leg,
              "D_trend_median_bp": float(np.median(D_tr)), "D_candidates_median_bp": float(np.nanmedian(D_ca)),
              "pktaud_realised_delta_sd_reported": float(np.median([c["se_cr1"] * c["n"] ** 0.5 for c in rp["pktaud_er_cells"].values()]))}
    for cell, D_ in (("trend", D_tr), ("candidates", D_ca)):
        inv = 1.0 / D_[np.isfinite(D_)]
        mu, sd = float(m_leg * np.mean(inv)), float(sd_leg * np.sqrt(np.mean(inv ** 2)))
        er_out[f"{cell}_expected_mean_delta_R"] = mu
        er_out[f"{cell}_sd_delta_R"] = sd
    sd_t, mu_t = er_out["trend_sd_delta_R"], er_out["trend_expected_mean_delta_R"]
    sd_c, mu_c = er_out["candidates_sd_delta_R"], er_out["candidates_expected_mean_delta_R"]
    from ai_trader.research.costaud import common as CC

    n_tu = len(F.trend_units(CC.AS_OF, C.BASE_LO, C.BASE_HI))
    er_out["trend_units_dec_1_28_incl_open"] = n_tu
    er_out["power_trend_at_dec_count_deff2"] = C.power_tost(mu_t, sd_t, n_tu, deff=2.0)
    er_out["power_trend_n57_deff2"] = C.power_tost(mu_t, sd_t, 57, deff=2.0)
    er_out["power_trend_at_dec_count_shift_x2"] = C.power_tost(2 * mu_t, sd_t, n_tu, deff=2.0)
    er_out["power_candidates_31_days_deff20"] = C.power_tost(mu_c, sd_c, max(n_ca, 1), deff=20.0)
    er_out["power_candidates_shift_x2_deff20"] = C.power_tost(2 * mu_c, sd_c, max(n_ca, 1), deff=20.0)
    er_out["note"] = ("entry-time delta = (peg - 1.3 + symbol slip - 2.0) bp / D; mean and sd from December design inputs, no January data; "
                      "deff 2 for same-day trend entries (spec A / B share entries), 20 for candidates repeated every session")
    out["AUD-ER-MEAS-L"] = er_out
    # PS-1(d) nulls: COSTTRT's MAE arm with the December unit values shuffled within tier gives ratio about 1 or more; SWEEP's
    # partial with the second-part shares permuted gives about 0
    from ai_trader.research.costtrt import common as CT
    from ai_trader.research.costtrt import stats as TS
    from ai_trader.research.sweep import common as SW

    fitA = json.loads((CT_OUT / "fit_A.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(C.SEED + 900)
    nulls = {}
    for trait in ("TAKSLIP", "PEGCOST"):
        units = fitA[trait]["units"]
        A = TS._part(trait, "mean", "A", units)
        B = TS._part(trait, "mean", "B", units)
        ti = np.array([int(u.split("|")[1]) for u in units])
        rs = []
        for _ in range(200):
            xa = A["x"].copy()
            for k in (0, 1, 2):
                idx = np.flatnonzero(ti == k)
                xa[idx] = xa[rng.permutation(idx)]
            rs.append(CT.mae_arm(xa, B["x"], A["ref"][ti], reps=200, seed=int(rng.integers(1 << 30)))["ratio"])
        nulls[f"{trait}_shuffled_within_tier_ratio"] = {"mean": float(np.mean(rs)), "p5": float(np.quantile(rs, 0.05)), "p95": float(np.quantile(rs, 0.95)),
                                                        "share_passing_0.8": float(np.mean(np.array(rs) < C.MAE_BAR))}
    s = base["sweep"]
    units = sorted(k for k, v in s["symbols"].items() if v["fills"] >= C.MIN_FILLS)
    sh = np.array([sum(s["S"][u]) / sum(s["N"][u]) for u in units])
    cost = np.array([s["symbols"][u]["cost"] for u in units])
    tier = np.array([s["symbols"][u]["tier"] for u in units])
    pr = [SW.partial_spearman(sh, sh[rng.permutation(len(sh))], cost, tier) for _ in range(500)]
    nulls["sweep_partial_permuted"] = {"mean": float(np.mean(pr)), "p95": float(np.quantile(pr, 0.95)), "share_ge_0.5": float(np.mean(np.array(pr) >= 0.5))}
    out["PS1d_nulls"] = nulls
    C.save("premise_power.json", out)
    return out


# ============================================================================================ rehearse (mechanics only)
def rehearse() -> dict:
    """Every read-time function run end to end on a December mini-window (2026-12-10 .. 12-11, 12 pass symbols plus the units'
    symbols) at COSTAUD's read time: a crash test. Only shapes and the presence of verdict fields are saved; no statistic value
    is written or printed (the window is parent data and is not a test of anything)."""
    from ai_trader.research.costaud import common as CC

    from . import later as L

    as_of = CC.AS_OF
    lks = F.lakes()
    base = json.loads(C.BASE_FILE.read_text(encoding="utf-8"))
    out = {}
    turn = F.turnover_table(as_of, [PATH_WARM, PATH_LO, PATH_LO + timedelta(days=1)], lks)
    cov = F.coverage(turn, [PATH_LO, PATH_LO + timedelta(days=1)])
    out["coverage_keys"] = sorted(cov)
    inst = F.instruments(as_of)
    tu = F.trend_units(as_of, PATH_LO, PATH_HI)
    cu = F.candidate_units(PATH_LO, PATH_HI)
    units = tu + cu
    by_sym = {}
    for u in units:
        by_sym.setdefault(u["symbol"], []).append(u)
    syms_all = F.pass_symbols(turn, inst, list(by_sym))
    syms = sorted(set(syms_all[:12]) | set(by_sym))
    r = F.run_pass(as_of, PATH_WARM, PATH_LO, PATH_HI, PATH_TAIL, syms, turn, by_sym, lks, inst)
    D, P, U = r["D"], r["P"], r["U"]
    out["shapes"] = {"pass_symbols_all": len(syms_all), "pass_symbols_used": len(syms), "D": D.height, "P": P.height, "U": U.height,
                     "trend_units": len(tu), "candidate_units": len(cu)}
    a = F.slipt_stat(P)
    t = F.mae_stat(F.taker_units(D), base["taker"], seed=C.SEED + 11)
    tf = F.tf_arm(D, base["tf"], seed=C.SEED + 13)
    pgs = F.mae_stat(F.peg_units(P), base["peg"], seed=C.SEED + 21)
    sw = F.sweep_stat(F.sweep_tables(P), base["sweep"], seed=C.SEED + 31)
    E = F.er_table(units, U, F.symbol_slip_means(D))
    e = F.er_stat(E, seed=C.SEED + 41)
    bars = L._bars_through(as_of)
    out["verdict_fields"] = {"AUD-SLIPT-P-L": "verdict" in a["rule"], "OSA-TAKSLIP-L": "verdict" in t["rule"], "OSA-PEGCOST-L": "verdict" in pgs["rule"],
                             "TRT-SWEEP-SHARE-L": "verdict" in sw["rule"], "AUD-ER-MEAS-L": "verdict" in e["rule"], "tf_arm_keys": sorted(tf)}
    out["er_units_measured"] = int(E.filter(pl.col("delta").is_not_nan()).height) if E.height else 0
    out["er_units_total"] = E.height
    out["bars_through_jan31_now"] = bars
    out["ran"] = all(out["verdict_fields"][k] for k in C.IDS)
    C.save("premise_rehearse.json", out)
    return out


# ============================================================================================ all
def _refuses() -> bool:
    from . import later as L

    try:
        L.read(now=datetime(2027, 2, 2, 23, tzinfo=UTC))
    except SystemExit as e:
        return "refuses" in str(e)
    return False


def all_() -> dict:
    from . import later as L

    checks = {}
    parts = {}
    for nm in ("premise_freeze", "premise_repro", "premise_path", "premise_feed", "premise_power", "premise_rehearse"):
        parts[nm] = C.load(f"{nm}.json") if (C.OUT / f"{nm}.json").exists() else None
        checks[f"{nm}.json present"] = parts[nm] is not None
    for nm in ("premise_repro", "premise_path"):
        if parts[nm]:
            for k, v in parts[nm]["checks"].items():
                checks[f"{nm}: {k}"] = bool(v)
    checks["rehearsal: every read-time function ran end to end on a December mini-window"] = bool(parts["premise_rehearse"] and parts["premise_rehearse"]["ran"])
    checks["base_dec.json sha256 = common.BASE_SHA256"] = C.sha_file(C.BASE_FILE) == C.BASE_SHA256
    checks["base_dec.json sha256 = freeze output"] = parts["premise_freeze"] is not None and parts["premise_freeze"]["sha256"] == C.sha_file(C.BASE_FILE)
    # synthetic rule checks
    t_ok = {"liquid": {"mean": 1.8, "se": 0.15, "df": 11, "p_gt": 0.004}, "mid": {"mean": 3.4, "se": 0.2, "df": 30, "p_gt": 1e-8}, "illiquid": {"mean": 4.3, "se": 0.2, "df": 30, "p_gt": 1e-9}}
    checks["slipt rule: supports"] = C.slipt_rule(t_ok)["verdict"] == "supports"
    checks["slipt rule: a tier outside +-1 bp is inconclusive"] = C.slipt_rule(t_ok | {"illiquid": {"mean": 5.4, "se": 0.2, "df": 30, "p_gt": 1e-9}})["verdict"] == "inconclusive"
    checks["slipt rule: liquid ub95 < 1.3 contradicts"] = C.slipt_rule(t_ok | {"liquid": {"mean": 1.0, "se": 0.1, "df": 11, "p_gt": 0.99}})["verdict"] == "contradicts"
    checks["slipt rule: a missing tier is inconclusive"] = C.slipt_rule({k: v for k, v in t_ok.items() if k != "liquid"})["verdict"] == "inconclusive"
    checks["mae rule"] = (C.mae_rule({"ratio": 0.5, "ratio_p5": 0.4, "ratio_p95": 0.62, "n": 60})["verdict"] == "supports"
                          and C.mae_rule({"ratio": 0.79, "ratio_p5": 0.6, "ratio_p95": 1.02, "n": 60})["verdict"] == "inconclusive"
                          and C.mae_rule({"ratio": 0.95, "ratio_p5": 0.85, "ratio_p95": 1.1, "n": 60})["verdict"] == "contradicts"
                          and C.mae_rule({"ratio": 0.5, "ratio_p5": 0.4, "ratio_p95": 0.6, "n": 9})["verdict"] == "inconclusive")
    tsw = {"n": 60, "partial": 0.6, "partial_unit": {"p10": 0.4}, "partial_day": {"p10": 0.45}, "partial_contra": False}
    checks["sweep rule"] = (C.sweep_rule(tsw)["verdict"] == "supports" and C.sweep_rule(tsw | {"partial_day": {"p10": 0.29}})["verdict"] == "inconclusive"
                            and C.sweep_rule(tsw | {"partial": 0.1, "partial_contra": True})["verdict"] == "contradicts")
    ce = {"n": 50, "pass": True, "fail": False}
    checks["er rule"] = (C.er_rule({"trend": ce, "candidates": {"n": 5, "pass": False, "fail": True}})["verdict"] == "supports"
                         and C.er_rule({"trend": ce, "candidates": {"n": 30, "pass": False, "fail": False}})["verdict"] == "inconclusive"
                         and C.er_rule({"trend": ce | {"pass": False, "fail": True}, "candidates": {"n": 0}})["verdict"] == "contradicts"
                         and C.er_rule({"trend": {"n": 10, "pass": True, "fail": False}, "candidates": {"n": 0}})["verdict"] == "inconclusive")
    checks["coverage rule: 28 / 31 ok, 27 / 31 data-failed"] = C.coverage_rule(28)["ok"] and not C.coverage_rule(27)["ok"]
    checks["delta_r: equal legs give 0; +1 bp on a 100 bp stop is +0.00903 R"] = (C.delta_r(100.0, 99.0, 3.3, 7.5, 3.3, 7.5) == 0.0
                                                                                      and abs(C.delta_r(100.0, 99.0, 3.3, 7.5, 4.3, 7.5) - 0.01 / 1.108) < 1e-9)
    checks["priors: charter v4 min(analyst / 1.5, cap)"] = [C.prior(h) for h in C.IDS] == [0.3, 0.3, 0.2, 0.2, 0.15]
    checks["read refuses before 2027-02-03"] = _refuses()
    now = L.pins()
    diff = sorted(k for k in set(now) | set(L.PINS) if now.get(k) != L.PINS.get(k))
    checks["later.PINS equal the code"] = not diff
    out = {"all_pass": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}, "pins_diff": diff, "pins": now, "ran_at": datetime.now(UTC).isoformat(),
           "feed": {k: parts["premise_feed"][k] for k in ("premise", "linear_flow_live", "january_kept_through_reads_under_current_budget", "disk_floor_after_january")} if parts["premise_feed"] else None}
    C.save("premise.json", out)
    print(json.dumps(C.jsonable({"all_pass": out["all_pass"], "failed": [k for k, v in checks.items() if not v], "pins_diff": diff})))
    return out


STEPS = {"freeze": freeze, "repro": repro, "path": path, "feed": feed, "power": power, "rehearse": rehearse, "all": all_}

if __name__ == "__main__":
    r = STEPS[sys.argv[1]]()
    if sys.argv[1] != "all":
        print(json.dumps(C.jsonable({k: v for k, v in r.items() if k in ("checks", "all_pass", "sha256", "premise", "lake", "disk")} or r), indent=1)[:6000])
