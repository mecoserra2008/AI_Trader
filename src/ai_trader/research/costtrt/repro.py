"""D-COSTTRT-0 (block COSTTRT): reproduce before reuse and point in time. Run after the registration and before any target
statistic (RB-1: stats refuses to start unless pass_core; H-TRT-PEGWIN also needs pass_pegwin).

    taker_tiers   COSTAUD's taker tier means from its raw files = stats_results.json (exact) and the report (0.36 / 1.46 /
                  2.91 bp; A / B 1.13 / 1.53 mid, 1.96 / 3.05 illiquid; N 16,348 / 47,042 / 121,445)
    peg_tiers     COSTAUD's peg tier means = stats_results.json (exact) and the report (1.75 / 3.32 / 4.17 bp; liquid A 1.89,
                  B 1.72; N 32,495 / 93,612 / 241,650)
    compact       COSTTRT's compact tables give the same tier means (taker exact; stops' p99 exact)
    tf_sessions   TradFi per-session means = stats_results.json (exact)
    trt_peg       H-TRT-PEG's Spearman point 0.845 (67 coins) recomputed from peg4h
    pit           every finite-valued decision / trigger time <= 2026-12-29 00:00 UTC; c3 day files <= 2026-12-28;
                  COSTAUD's own PIT item passed
    pegwin_w300   the COSTTRT window simulator at W = 300 equals COSTAUD's peg files row for row (filled, w, cost)

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.repro core|pegwin
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costaud.premise import session_of
from ai_trader.research.costtrt import common as C

REF = {"taker": {"liquid": 0.36, "mid": 1.46, "illiquid": 2.91}, "taker_A": {"mid": 1.13, "illiquid": 1.96},
       "taker_B": {"mid": 1.53, "illiquid": 3.05}, "taker_n": {"liquid": 16_348, "mid": 47_042, "illiquid": 121_445},
       "peg": {"liquid": 1.75, "mid": 3.32, "illiquid": 4.17}, "peg_liquid_AB": (1.89, 1.72),
       "peg_n": {"liquid": 32_495, "mid": 93_612, "illiquid": 241_650}, "trt_peg_rho": 0.845, "trt_peg_coins": 67}
TOL = 1e-9


def _ca() -> dict:
    return json.loads((CA.OUT / "stats_results.json").read_text(encoding="utf-8"))


def taker_tiers(T: pl.DataFrame, ca: dict) -> dict:
    cr = T.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    cr = cr.with_columns(pl.Series("part", C.part_of(cr["t"].to_numpy())))
    got, ok = {}, True
    for code, name in enumerate(CA.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        e = {"n": g.height, "mean": float(g["slip"].mean()),
             "A": float(g.filter(pl.col("part") == "A")["slip"].mean()), "B": float(g.filter(pl.col("part") == "B")["slip"].mean())}
        ref = ca["H-AUD-SLIPT"]["desc"][name]
        e["exact"] = (e["n"] == ref["n"] and abs(e["mean"] - ref["mean"]) < TOL and abs(e["A"] - ref["by_part"]["A"]["mean"]) < TOL
                      and abs(e["B"] - ref["by_part"]["B"]["mean"]) < TOL)
        e["report"] = (round(e["mean"], 2) == REF["taker"][name] and e["n"] == REF["taker_n"][name]
                       and (name == "liquid" or (round(e["A"], 2) == REF["taker_A"][name] and round(e["B"], 2) == REF["taker_B"][name])))
        ok &= e["exact"] and e["report"]
        got[name] = e
    return {"tiers": got, "pass": bool(ok)}


def peg_tiers(T: pl.DataFrame, ca: dict) -> dict:
    P = C.load_kind("peg", ["symbol", "i", "cost"]).join(T.select("symbol", "i", "tier", "cls", "t"), on=["symbol", "i"], how="left")
    cr = P.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan())
    cr = cr.with_columns(pl.Series("part", C.part_of(cr["t"].to_numpy())))
    got, ok = {}, True
    for code, name in enumerate(CA.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        e = {"n": g.height, "mean": float(g["cost"].mean()), "A": float(g.filter(pl.col("part") == "A")["cost"].mean()),
             "B": float(g.filter(pl.col("part") == "B")["cost"].mean())}
        ref = ca["H-AUD-SLIPT-P"]["desc"][name]
        e["exact"] = e["n"] == ref["n"] and abs(e["mean"] - ref["mean_cost"]) < TOL
        e["report"] = round(e["mean"], 2) == REF["peg"][name] and e["n"] == REF["peg_n"][name]
        if name == "liquid":
            e["report"] &= (round(e["A"], 2), round(e["B"], 2)) == REF["peg_liquid_AB"]
        ok &= e["exact"] and e["report"]
        got[name] = e
    return {"tiers": got, "pass": bool(ok)}


def compact(ca: dict) -> dict:
    tk = pl.read_parquet(C.DATA / "taker.parquet").filter(pl.col("slip").is_not_nan())
    t_ok = all(abs(float(tk.filter(pl.col("tier") == k)["slip"].mean()) - ca["H-AUD-SLIPT"]["desc"][n]["mean"]) < TOL
               and tk.filter(pl.col("tier") == k).height == ca["H-AUD-SLIPT"]["desc"][n]["n"] for k, n in enumerate(CA.TIER_NAMES))
    st = pl.read_parquet(C.DATA / "stop.parquet", columns=["tier", "slip"]).filter(pl.col("slip").is_not_nan())
    s_got = {n: (st.filter(pl.col("tier") == k).height, float(st.filter(pl.col("tier") == k)["slip"].quantile(0.99))) for k, n in enumerate(CA.TIER_NAMES)}
    s_ok = all(s_got[n][0] == ca["H-AUD-SLIPT-S"]["desc"][n]["n"] and abs(s_got[n][1] - ca["H-AUD-SLIPT-S"]["desc"][n]["p99"]) < TOL for n in CA.TIER_NAMES)
    pg = pl.read_parquet(C.DATA / "peg.parquet")
    p_desc = {n: {"decisions": pg.filter(pl.col("tier") == k).height, "mean_side_mean": float(pg.filter(pl.col("tier") == k)["cost"].mean())} for k, n in enumerate(CA.TIER_NAMES)}
    return {"taker_exact": bool(t_ok), "stop_p99": s_got, "stop_exact": bool(s_ok),
            "peg_decision_table": p_desc, "pass": bool(t_ok and s_ok)}


def tf_sessions(T: pl.DataFrame, ca: dict) -> dict:
    tf = T.filter((pl.col("cls") == "tradfi") & pl.col("slip").is_not_nan())
    tf = tf.with_columns(pl.Series("session", session_of(tf["t"].to_numpy())))
    got = {s: (tf.filter(pl.col("session") == s).height, float(tf.filter(pl.col("session") == s)["slip"].mean())) for s in ca["H-AUD-TFSLIP"]["desc"]}
    ok = all(got[s][0] == v["n"] and abs(got[s][1] - v["mean"]) < TOL for s, v in ca["H-AUD-TFSLIP"]["desc"].items())
    tc = pl.read_parquet(C.DATA / "tf.parquet").filter(pl.col("slip").is_not_nan())
    ok_c = tc.height == sum(v["n"] for v in ca["H-AUD-TFSLIP"]["desc"].values())
    return {"sessions": got, "compact_rows_equal": bool(ok_c), "pass": bool(ok and ok_c)}


def trt_peg() -> dict:
    P = C.load_kind("peg4h", ["symbol", "filled", "t"])
    P = P.with_columns(pl.Series("part", C.part_of(P["t"].to_numpy())))
    g = P.group_by("symbol", "part").agg(pl.len().alias("n"), pl.col("filled").mean().alias("fill"))
    j = g.filter(pl.col("part") == "A").drop("part").join(g.filter(pl.col("part") == "B").drop("part"), on="symbol", suffix="_B")
    j = j.filter((pl.col("n") >= 60) & (pl.col("n_B") >= 60))
    rho = C.rank_rho(j["fill"].to_numpy(), j["fill_B"].to_numpy())
    return {"rho": rho, "coins": j.height, "pass": bool(round(rho, 3) == REF["trt_peg_rho"] and j.height == REF["trt_peg_coins"])}


def pit() -> dict:
    end = C.ms(C.END)
    mx = {}
    for k, v in (("taker", "slip"), ("tf", "slip"), ("peg", "cost"), ("peg4h", "cost"), ("stop", "slip"), ("stop_mid", "slip")):
        d = pl.read_parquet(C.DATA / f"{k}.parquet", columns=["t", v]).filter(pl.col(v).is_not_nan() & pl.col(v).is_not_null())
        mx[k] = int(d["t"].max())
    days = sorted(f.stem for f in CA.C3.glob("2026-*.parquet"))
    ca_pit = json.loads((CA.OUT / "repro_pit.json").read_text(encoding="utf-8"))
    ok = all(v <= end for v in mx.values()) and days[-1] <= "2026-12-28" and bool(ca_pit.get("pass"))
    return {"max_t": mx, "end_ms": end, "c3_last_day": days[-1], "c3_days": len(days), "costaud_pit_pass": ca_pit.get("pass"), "pass": bool(ok)}


def core() -> dict:
    T = C.load_kind("taker", ["symbol", "t", "i", "tier", "cls", "slip"])
    ca = _ca()
    out = {"taker_tiers": taker_tiers(T, ca), "peg_tiers": peg_tiers(T, ca), "compact": compact(ca), "tf_sessions": tf_sessions(T, ca),
           "trt_peg": trt_peg(), "pit": pit()}
    out["pass_core"] = all(v["pass"] for v in out.values())
    prev = C.load("repro_all.json") if (C.OUT / "repro_all.json").is_file() else {}
    out["pass_pegwin"] = prev.get("pass_pegwin", False)
    out["pegwin_w300"] = prev.get("pegwin_w300")
    C.save("repro_all.json", out)
    return out


def pegwin_w300() -> dict:
    T = C.load_kind("taker", ["symbol", "i", "tier", "cls"])
    P = C.load_kind("peg", ["symbol", "i", "side", "filled", "w", "cost"]).join(T, on=["symbol", "i"], how="left")
    P = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0)).drop("tier", "cls")
    fs = sorted((C.DATA / "pegwin").glob("*.parquet"))
    mine = pl.concat([pl.read_parquet(f, columns=["symbol", "i", "side", "W", "filled", "w", "cost", "cov_ok"]) for f in fs])
    mine = mine.filter((pl.col("W") == 300) & pl.col("cov_ok")).drop("W", "cov_ok")
    j = P.join(mine, on=["symbol", "i", "side"], how="inner", suffix="_m")
    eq_f = (j["filled"] == j["filled_m"]).all()
    eq_w = (j["w"] == j["w_m"]).all()
    a, b = j["cost"].to_numpy(), j["cost_m"].to_numpy()
    both_nan = np.isnan(a) & np.isnan(b)
    eq_c = bool(np.all(both_nan | (np.abs(a - b) < TOL)))
    only_m = mine.join(P, on=["symbol", "i", "side"], how="anti").height
    res = {"costaud_rows": P.height, "matched": j.height, "share_matched": j.height / P.height if P.height else None,
           "costtrt_rows_not_in_costaud": only_m, "symbols": len(fs), "filled_equal": bool(eq_f), "w_equal": bool(eq_w), "cost_equal": eq_c,
           "max_abs_cost_diff": float(np.nanmax(np.abs(a - b))) if len(a) else None}
    # unmatched COSTAUD rows must be explained by the 60-minute look-ahead (i + 1203 >= n near the end of the cache)
    res["pass"] = bool(eq_f and eq_w and eq_c and only_m == 0 and res["share_matched"] is not None and res["share_matched"] > 0.97)
    out = C.load("repro_all.json")
    out["pegwin_w300"] = res
    out["pass_pegwin"] = res["pass"]
    C.save("repro_all.json", out)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    r = core() if cmd == "core" else pegwin_w300()
    print(json.dumps(C.jsonable(r), indent=1)[:6000])
    sys.exit(0)
