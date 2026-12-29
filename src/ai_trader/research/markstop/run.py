"""MARKSTOP run (after the registration commit): build the units, then the registered statistics.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name markstop_run --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.markstop.run build|stats

RB-1: refuses to start unless every premise part exists and passes and the registration block is on disk.
"""

from __future__ import annotations

import gc
import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.markstop import common as C

REG = C.ROOT / "research" / "hypotheses_pending" / "MARKSTOP.yaml"
TOST_R = 0.01
LAG_BAR = 5.0
WICK_BAR = 0.10
WICK_MIN_P = 0.60
RATIO_BAR = 2.0
MIN_RPI_BOTH = 10


def _gate() -> None:
    from ai_trader.research.markstop import premise as P

    if not P.gate() or not REG.is_file():
        raise SystemExit("RB-1: premise incomplete or registration missing; refusing to run")


def build() -> dict:
    from ai_trader.research.markstop import rpi as RP
    from ai_trader.research.markstop import units as U

    _gate()
    bars = C.lake_last_1h(C.coins(), C.utc(2026, 10, 1))
    trig, lag, wick = [], [], []
    for s in C.coins():
        cn = U.Coin(s, bars)
        tp, _ = U.trig_positions(cn)
        trig.append(tp)
        lag.append(U.lag_units(cn))
        wick.append(U.wick_units(cn))
        cn.free()
        del cn
        gc.collect()
        print("built", s, flush=True)
    pl.concat(trig).write_parquet(C.guard(C.OUT / "units_trig.parquet"))
    pl.concat(lag).write_parquet(C.guard(C.OUT / "units_lag.parquet"))
    pl.concat(wick).write_parquet(C.guard(C.OUT / "units_wick.parquet"))
    ev = RP.classify(RP.events())
    ev.write_parquet(C.guard(C.OUT / "units_rpi.parquet"))
    return {"trig": sum(x.height for x in trig), "lag": sum(x.height for x in lag), "wick": sum(x.height for x in wick), "rpi": ev.height}


def _parts(df: pl.DataFrame, tcol: str) -> pl.DataFrame:
    return df.with_columns(pl.Series("part", C.part_of(df[tcol].to_numpy())))


# ============================================================================ AUD-TRIG-NET
def stat_trig(U: pl.DataFrame) -> dict:
    U = _parts(U, "t")
    out = {}
    for geom in ("4s4h", "1s1h", "2s1h"):
        g = U.filter(pl.col("geom") == geom)
        res = {}
        for p in ("A", "B"):
            x = g.filter(pl.col("part") == p)
            ok = x.filter(pl.col("status") == "ok")
            n_valid = x.height
            n_trig_any = x.filter(pl.col("status") != "none").height
            r = C.mean_test(ok["d_c"].to_numpy(), ok["t"].to_numpy(), 0.0, "gt")
            rl = C.mean_test(ok["d_l"].to_numpy(), ok["t"].to_numpy(), 0.0, "gt")
            lo_only = ok.filter((pl.col("jL") >= 0) & (pl.col("qM") < 0))
            mk_only = ok.filter((pl.col("jL") < 0) & (pl.col("qM") >= 0))
            both = ok.filter((pl.col("jL") >= 0) & (pl.col("qM") >= 0))
            r.update({"positions_valid": n_valid, "stopped_any": n_trig_any, "stopped_ok": ok.height,
                      "share_stopped": n_trig_any / n_valid if n_valid else None,
                      "per_position_mean_c": (r.get("mean") or 0) * (n_trig_any / n_valid) if n_valid and r.get("mean") is not None else None,
                      "tost_immaterial_c": bool(r.get("lo5") is not None and r["lo5"] > -TOST_R and r["hi95"] < TOST_R),
                      "lenient": {k: rl.get(k) for k in ("mean", "lo5", "hi95", "p_reg", "p_opp", "p_analytic")},
                      "decomp": {"last_only_stop": {"n": lo_only.height, "mean_d_c": float(lo_only["d_c"].mean()) if lo_only.height else None},
                                 "mark_only_stop": {"n": mk_only.height, "mean_d_c": float(mk_only["d_c"].mean()) if mk_only.height else None},
                                 "both_stop": {"n": both.height, "mean_d_c": float(both["d_c"].mean()) if both.height else None,
                                               "mean_d_l": float(both["d_l"].mean()) if both.height else None}},
                      "by_class": {c: {"n": y.height, "mean_d_c": float(y["d_c"].mean()) if y.height else None,
                                       "mean_d_l": float(y["d_l"].mean()) if y.height else None}
                                   for c, y in (("crypto", ok.filter(~pl.col("symbol").is_in(list(C.TRADFI)))),
                                                ("tradfi", ok.filter(pl.col("symbol").is_in(list(C.TRADFI)))))},
                      "excluded": {s: x.filter(pl.col("status") == s).height for s in ("last_unlocated", "last_missed", "mark_fill_missing")}})
            res[p] = r
        okall = g.filter(pl.col("status") == "ok")
        res["per_coin"] = {s: {"n": y.height, "mean_d_c": float(y["d_c"].mean()), "mean_d_l": float(y["d_l"].mean())}
                           for (s,), y in okall.group_by(["symbol"])}
        out[geom] = res
    return out


# ============================================================================ MEC-MARKLAG
def stat_lag(U: pl.DataFrame) -> dict:
    U = _parts(U.filter(pl.col("status") == "ok"), "t_cross")
    res = {}
    cr = U.filter(~pl.col("symbol").is_in(list(C.TRADFI)))
    for p in ("A", "B"):
        x = cr.filter(pl.col("part") == p)
        r = C.mean_test(x["extra_l"].to_numpy(), x["t_cross"].to_numpy(), LAG_BAR, "lt")
        lag = x["lag_min"].to_numpy()
        r.update({"mean_extra_c": float(x["extra_c"].mean()), "mean_beyond_L": float(x["beyond_L"].mean()), "mean_beyond_Ml": float(x["beyond_Ml"].mean()),
                  "lag_dist": {"mark_earlier": float((lag < 0).mean()), "0": float((lag == 0).mean()), "1": float((lag == 1).mean()),
                               "2": float((lag == 2).mean()), "gt2": float((lag > 2).mean())},
                  "by_level": {lv: {"n": y.height, "mean_extra_l": float(y["extra_l"].mean()), "mean_extra_c": float(y["extra_c"].mean())}
                               for (lv,), y in x.group_by(["level"])}})
        res[p] = r
    tf = U.filter(pl.col("symbol").is_in(list(C.TRADFI)))
    res["tradfi"] = {p: {"n": y.height, "mean_extra_l": float(y["extra_l"].mean()) if y.height else None,
                         "mean_extra_c": float(y["extra_c"].mean()) if y.height else None} for p, y in (("A", tf.filter(pl.col("part") == "A")), ("B", tf.filter(pl.col("part") == "B")))}
    res["per_coin"] = {s: {"n": y.height, "mean_extra_l": float(y["extra_l"].mean())} for (s,), y in U.group_by(["symbol"])}
    return res


# ============================================================================ REP-WICK-1M
def stat_wick(U: pl.DataFrame) -> dict:
    from ai_trader.research.repl2b import wick as W

    U = _parts(U.filter((pl.col("status") == "ok") & pl.col("outcome_ok")), "t_cross")
    res = {}
    for cls in ("crypto", "tradfi"):
        x = U.filter(pl.col("symbol").is_in(list(C.TRADFI)) if cls == "tradfi" else ~pl.col("symbol").is_in(list(C.TRADFI)))
        res[cls] = {}
        for p in ("A", "B"):
            y = x.filter(pl.col("part") == p)
            lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
            if lo.height < 30 or bo.height < 30:
                res[cls][p] = {"n_last_only": lo.height, "n_both": bo.height, "data_short": True}
                continue
            r = W.delta_stats(lo, bo, "safe15")
            r["recover_median_min"] = {"last_only": float(lo.filter(pl.col("recover_min") > 0)["recover_min"].median() or np.nan),
                                       "both": float(bo.filter(pl.col("recover_min") > 0)["recover_min"].median() or np.nan),
                                       "never_240_last_only": float((lo["recover_min"] < 0).mean()), "never_240_both": float((bo["recover_min"] < 0).mean())}
            r["by_k"] = {str(k): {"p_last_only": float(lo.filter(pl.col("k") == k)["safe15"].mean()) if lo.filter(pl.col("k") == k).height else None,
                                  "p_both": float(bo.filter(pl.col("k") == k)["safe15"].mean()) if bo.filter(pl.col("k") == k).height else None}
                         for k in (1.5, 2.5, 4.0)}
            r["n_next_minute_excluded"] = y.filter(pl.col("ctype") == "next_minute").height
            r["n_mark_first"] = y.filter(pl.col("ctype") == "mark_first").height
            res[cls][p] = r
    return res


# ============================================================================ MEC-MARKTF
def stat_tf(U: pl.DataFrame) -> dict:
    from ai_trader.research.markstop import rpi as RP
    from ai_trader.research.markstop import units as UU

    x = U.filter(pl.col("symbol").is_in(list(C.TRADFI)) & (pl.col("status") == "ok") & pl.col("ctype").is_in(["last_only", "both"]))
    x = _parts(x, "t_cross").with_columns(pl.Series("cash", UU.us_cash(x["t_cross"].to_numpy())))
    res = {}
    for p in ("A", "B"):
        y = x.filter(pl.col("part") == p)
        off, cash = y.filter(~pl.col("cash")), y.filter(pl.col("cash"))
        r = RP.ratio_test((off["ctype"] == "last_only").to_numpy(), C.cluster_ids(off["t_cross"].to_numpy()),
                          (cash["ctype"] == "last_only").to_numpy(), C.cluster_ids(cash["t_cross"].to_numpy()), thr=RATIO_BAR)
        r["per_symbol"] = {s: {"share_off": float((z.filter(~pl.col("cash"))["ctype"] == "last_only").mean()) if z.filter(~pl.col("cash")).height else None,
                               "share_cash": float((z.filter(pl.col("cash"))["ctype"] == "last_only").mean()) if z.filter(pl.col("cash")).height else None,
                               "n_off": z.filter(~pl.col("cash")).height, "n_cash": z.filter(pl.col("cash")).height}
                           for (s,), z in y.group_by(["symbol"])}
        res[p] = r
    return res


# ============================================================================ MEC-RPI-TRIG
def stat_rpi(E: pl.DataFrame) -> dict:
    from ai_trader.research.markstop import rpi as RP

    x = E.filter(~pl.col("symbol").is_in(list(C.TRADFI)) & pl.col("mark_ok") & pl.col("ctype").is_in(["last_only", "both"]))
    x = _parts(x, "ms_j")
    res = {}
    for p in ("A", "B"):
        y = x.filter(pl.col("part") == p)
        lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
        r = RP.ratio_test(lo["rpi"].to_numpy(), C.cluster_ids(lo["ms_j"].to_numpy()), bo["rpi"].to_numpy(), C.cluster_ids(bo["ms_j"].to_numpy()), thr=RATIO_BAR)
        if r.get("rpi_both", 0) < MIN_RPI_BOTH:
            r["data_short"] = True
        r["by_tier"] = {int(t): {"n_lo": z.filter(pl.col("ctype") == "last_only").height, "rpi_lo": int(z.filter(pl.col("ctype") == "last_only")["rpi"].sum()),
                                 "n_both": z.filter(pl.col("ctype") == "both").height, "rpi_both": int(z.filter(pl.col("ctype") == "both")["rpi"].sum())}
                        for (t,), z in y.group_by(["tier"])}
        res[p] = r
    return res


def stats() -> dict:
    _gate()
    R = {"trig": stat_trig(pl.read_parquet(C.OUT / "units_trig.parquet")),
         "lag": stat_lag(pl.read_parquet(C.OUT / "units_lag.parquet"))}
    W = pl.read_parquet(C.OUT / "units_wick.parquet")
    R["wick"] = stat_wick(W)
    R["tf"] = stat_tf(W)
    del W
    R["rpi"] = stat_rpi(pl.read_parquet(C.OUT / "units_rpi.parquet"))
    C.save("results.json", R)
    return R


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    r = build() if cmd == "build" else stats()
    print(json.dumps(C.jsonable(r), indent=1)[:4000])
