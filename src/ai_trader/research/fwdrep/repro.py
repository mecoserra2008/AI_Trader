"""FWDREP reproductions on PRE-registration data (labelled reproductions, not results; no result row is recorded).

Each frozen read is run on its source survivor's own window and must return the published numbers:

  wick     H-MEC-WICK (REPL-2b, data/research/repl2b/res_wick.json): Parts A / B, crypto, +1h; and a start-invariance check
           (units built from 2026-11-20 equal units built from 2026-09-20 / 10-01 for every entry from 2026-12-01), which
           licenses the forward read's later bar start.
  markgap  H-TRT-MARKGAP (RISKTRT, data/research/risktrt/res_markgap.json and markgap_units.parquet): the units, the 55
           coins, rho, the medians; the coin-bootstrap quantiles in RISKTRT's row order.
  tfpeg    H-REP-TFPEG (COSTREP, scratchpad/costrep/out/stats_results.json): the 35 perps' peg rows rebuilt from COSTAUD's
           c3 cache equal COSTAUD's frozen peg files row for row; the Part A / B clustered means, SEs, dfs and p.
  cspot    H-REP-COST-SPOT (COSTREP): the 20 pairs' taker rows rebuilt from COSTREP's s3 cache equal its spot/taker files;
           rho, both bootstraps and the analytic p (bar 0.3, the source's rule).

Then `freeze` writes the reference data the reads use (research/hypotheses_pending/FWDREP_frozen.json: the WICK universe,
MARKGAP's December shares, TFPEG's cheap / dear groups from the Nov-Dec per-symbol means, CSPOT's December pair-day sums)
and data/research/fwdrep/repro.json; `pins` writes FWDREP_pins.json. Every step is light (under 1.2 GB):

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name fwdrep_repro --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fwdrep.repro wick|tfpeg|cspot|freeze|pins
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fwdrep import common as C

TOL = 1e-9
REPL2B_WICK = C.ROOT / "data" / "research" / "repl2b" / "res_wick.json"
RISKTRT_MG = C.ROOT / "data" / "research" / "risktrt" / "res_markgap.json"
RISKTRT_UNITS = C.ROOT / "data" / "research" / "risktrt" / "markgap_units.parquet"
COSTREP_STATS = C.ROOT / "scratchpad" / "costrep" / "out" / "stats_results.json"
CHEAP_MAX, DEAR_MIN = 1.5, 3.5          # bp, Nov-Dec per-symbol mean peg cost (COSTREP's two printed groups)


def _cmp(got: dict, want: dict, keys, tol=TOL) -> dict:
    diffs = {}
    for k in keys:
        g, w = got.get(k), want.get(k)
        if g is None or w is None:
            diffs[k] = None if g == w else float("inf")
        else:
            diffs[k] = abs(float(g) - float(w))
    bad = {k: v for k, v in diffs.items() if v is None or not np.isfinite(v) or v > tol} if diffs else {}
    bad = {k: v for k, v in bad.items() if v is not None}
    return {"max_abs_diff": max((v for v in diffs.values() if v is not None), default=0.0), "bad": bad, "pass": not bad}


# ============================================================================ WICK + MARKGAP
def wick_markgap() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.fwdrep import wick as WK
    from ai_trader.research.repl2b import common as RC2
    from ai_trader.research.repl2b import wick as W
    from ai_trader.research.risktrt import markgap as MG

    units, _cov = WK.build_window(W.AS_OF, RC2.utc(2026, 9, 20), RC2.utc(2026, 10, 1))
    crypto = sorted(units.filter(pl.col("cls") == "crypto")["symbol"].unique().to_list())
    pub = json.loads(REPL2B_WICK.read_text(encoding="utf-8"))["crypto"]
    parts = {"A": W.PART_A, "B": (W.PART_B0, C.JAN1)}
    got = WK.wick_parts(units, crypto, parts)
    keys = ("n_last_only", "n_both", "days", "p_last_only", "p_both", "delta", "lb95", "ub95", "p_reg", "p_opp", "se_analytic", "z_analytic", "p_analytic")
    wick = {p: {"got": {k: got[p].get(k) for k in keys}, **_cmp(got[p], pub[p]["plus1h"], keys)} for p in parts}

    # start invariance: units from a later bar start equal the full build for entries from 2026-12-01
    late, _ = WK.build_window(W.AS_OF, RC2.utc(2026, 11, 20), RC2.utc(2026, 11, 20))
    kc = ["symbol", "t", "k", "side", "fl", "fm", "stop", "sig", "c0", "c1", "c4"]
    d0 = C.ms(datetime(2026, 12, 1, tzinfo=UTC))
    a = units.filter(pl.col("t") >= d0).select(kc).sort(["symbol", "t", "k", "side"])
    b = late.filter(pl.col("t") >= d0).select(kc).sort(["symbol", "t", "k", "side"])
    inv = {"rows_full": a.height, "rows_late": b.height, "equal": bool(a.height == b.height and a.equals(b, null_equal=True))}
    del late, a, b

    # MARKGAP: units equal RISKTRT's file; the trait statistic in RISKTRT's row order
    mk = ["symbol", "t", "k", "side", "fl", "fm", "cls", "dis"]
    mine = units.select(mk).sort(["symbol", "t", "k", "side"])
    theirs = pl.read_parquet(RISKTRT_UNITS).select(mk).sort(["symbol", "t", "k", "side"])
    units_equal = bool(mine.height == theirs.height and mine.equals(theirs, null_equal=True))
    del mine, theirs
    j = MG.per_coin(units.select(mk))
    y = j.filter((pl.col("cls") == "crypto") & (pl.col("n") >= MG.MIN_UNITS) & (pl.col("n_B") >= MG.MIN_UNITS))
    r = CC.spearman_boot(y["share"].to_numpy(), y["share_B"].to_numpy())
    r["p_analytic"] = RC2.fisher_z_p(r["rho"], r["n"], MG.RHO_LB)
    r["share_A_median"] = float(y["share"].median())
    r["share_B_median"] = float(y["share_B"].median())
    pub_mg = json.loads(RISKTRT_MG.read_text(encoding="utf-8"))["crypto"]
    exact = _cmp(r, pub_mg, ("n", "rho", "p_analytic", "share_A_median", "share_B_median"))
    boot = _cmp(r, pub_mg, ("p10", "p5", "p95", "p_le03", "share_lt05"))
    ys = y.sort("symbol")
    rs = CC.spearman_boot(ys["share"].to_numpy(), ys["share_B"].to_numpy())
    markgap = {"units_equal_risktrt_file": units_equal, "exact": exact, "bootstrap_in_risktrt_order": boot,
               "got": {k: r.get(k) for k in ("n", "rho", "p10", "p5", "p95", "p_le03", "p_analytic", "share_A_median", "share_B_median")},
               "sorted_order_boot": {k: rs.get(k) for k in ("p10", "p5", "p95", "p_le03")},
               "pass": bool(units_equal and exact["pass"] and pub_mg["coins"] == y.height)}
    out = {"wick": {"parts": wick, "start_invariance": inv, "pass": bool(all(wick[p]["pass"] for p in parts) and inv["equal"])},
           "markgap": markgap}
    frozen = {"wick_universe": crypto,
              "markgap_december": {s: {"share": float(sb), "n": int(nb), "share_oct_nov": float(sa), "n_oct_nov": int(na)}
                                   for s, sa, na, sb, nb in ys.select("symbol", "share", "n", "share_B", "n_B").iter_rows()}}
    C.write_json("repro_wick_markgap.json", out)
    C.write_json("frozen_wick_markgap.json", frozen)
    return out


# ============================================================================ TFPEG
def tfpeg() -> dict:
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.fwdrep import cost as K
    from ai_trader.research.repl2b import pegf

    files = sorted(CA.C3.glob("2026-*.parquet"))
    inst = M.instruments()
    P = K.tf_rows(files, CA.DAY0, CA.END, inst)
    F = pl.concat([pl.read_parquet(CA.MEAS / "full" / "peg" / f"{s}.parquet", columns=["i", "side", "filled", "w", "cost"]).with_columns(pl.lit(s).alias("symbol"))
                   for s in C.TF_SYMBOLS], how="vertical_relaxed")
    J = P.join(F, on=["symbol", "i", "side"], how="full", suffix="_f", coalesce=True)
    both_nan = J["cost"].is_nan() & J["cost_f"].is_nan()
    dc = (J["cost"] - J["cost_f"]).abs().fill_nan(0.0).fill_null(float("inf"))
    rows = {"rows_mine": P.height, "rows_frozen": F.height, "rows_joined": J.height,
            "filled_equal": bool((J["filled"] == J["filled_f"]).fill_null(False).all()), "w_equal": bool((J["w"] == J["w_f"]).fill_null(False).all()),
            "cost_max_abs_diff": float(dc.filter(~both_nan).max()) if J.height else None,
            "nan_pattern_equal": bool((J["cost"].is_nan() == J["cost_f"].is_nan()).fill_null(False).all())}
    rows["pass"] = bool(rows["rows_mine"] == rows["rows_frozen"] == rows["rows_joined"] and rows["filled_equal"] and rows["w_equal"]
                        and rows["nan_pattern_equal"] and rows["cost_max_abs_diff"] is not None and rows["cost_max_abs_diff"] < TOL)
    fin = P.filter(pl.col("cost").is_not_nan())
    per = fin.group_by("symbol").agg(pl.len().alias("n"), pl.col("cost").mean().alias("mean")).sort("mean")
    cheap = sorted(per.filter(pl.col("mean") <= CHEAP_MAX)["symbol"].to_list())
    dear = sorted(per.filter(pl.col("mean") >= DEAR_MIN)["symbol"].to_list())
    groups = {"cheap": cheap, "dear": dear}
    st = K.tf_stats(P, groups, C.ms(CA.SPLIT), C.ms(CA.DAY0), C.ms(CA.END))
    pub = json.loads(COSTREP_STATS.read_text(encoding="utf-8"))["H-REP-TFPEG"]["primary"]
    lv = {h: _cmp(st["halves"][h]["level"], pub[h], ("n", "mean", "se", "df", "t", "p_gt", "p_lt")) for h in ("A", "B")}
    # the forward read takes ticks from the lake instruments history (repl2b.pegf): compare with MICRO's at December decisions
    dec_days = sorted({datetime.fromtimestamp(t / 1000, UTC).date() for t in fin.filter(pl.col("t") >= C.ms(CA.SPLIT))["t"].unique().to_list()})
    ih = pegf.instruments_history(dec_days)
    mism = {}
    for s in C.TF_SYMBOLS:
        t = fin.filter((pl.col("symbol") == s) & (pl.col("t") >= C.ms(CA.SPLIT)))["t"].unique().sort().to_numpy()
        if len(t) == 0:
            continue
        _, a = M.sym_meta(inst, s, t)
        _, b = M.sym_meta(ih, s, t)
        n_bad = int((~np.isclose(a, b, rtol=0, atol=0, equal_nan=True)).sum())
        if n_bad:
            mism[s] = n_bad
    out = {"rows": rows, "level": lv, "groups": groups, "nov_dec_means": dict(zip(per["symbol"].to_list(), per["mean"].to_list(), strict=True)),
           "desc_order": {h: st["halves"][h].get("order") for h in ("A", "B")},
           "lake_vs_micro_ticks_december": {"symbols_with_mismatch": mism, "decisions_checked_symbols": len(C.TF_SYMBOLS)},
           "pass": bool(rows["pass"] and all(lv[h]["pass"] for h in lv))}
    C.write_json("repro_tfpeg.json", out)
    C.write_json("frozen_tfpeg.json", {"tfpeg_groups": {**groups, "rule": f"Nov-Dec 2026 per-symbol mean peg cost (side rows): cheap <= {CHEAP_MAX} bp, dear >= {DEAR_MIN} bp",
                                                         "nov_dec_means": out["nov_dec_means"]}})
    return out


# ============================================================================ CSPOT
def cspot() -> dict:
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costrep import common as CR
    from ai_trader.research.fwdrep import cost as K

    files = sorted(CR.S3C.glob("2026-*.parquet"))
    T = K.spot_rows(files, CA.DAY0, CA.END)
    F = pl.concat([pl.read_parquet(CR.SPOT / "taker" / f"{s}.parquet", columns=["symbol", "t", "slip"]) for s in C.SPOT_PAIRS], how="vertical_relaxed")
    J = T.join(F, on=["symbol", "t"], how="full", suffix="_f", coalesce=True)
    both_nan = J["slip"].is_nan() & J["slip_f"].is_nan()
    d = (J["slip"] - J["slip_f"]).abs().fill_nan(0.0).fill_null(float("inf"))
    rows = {"rows_mine": T.height, "rows_frozen": F.height, "rows_joined": J.height,
            "slip_max_abs_diff": float(d.filter(~both_nan).max()) if J.height else None}
    rows["pass"] = bool(rows["rows_mine"] == rows["rows_frozen"] == rows["rows_joined"] and rows["slip_max_abs_diff"] is not None and rows["slip_max_abs_diff"] < TOL)
    udt = K.unit_day(T, C.ms(CA.SPLIT), C.ms(CA.DAY0), C.ms(CA.END))
    r = K.trait(udt.filter(pl.col("half") == "A").drop("half"), udt.filter(pl.col("half") == "B").drop("half"), 0.3)
    pub = json.loads(COSTREP_STATS.read_text(encoding="utf-8"))["SPOT"]["trait"]
    chk = {"rho": _cmp(r, pub, ("units", "rho", "p_analytic")),
           "unit_boot": _cmp(r["unit_boot"], pub["unit_boot"], ("reps", "p5", "p10", "p95", "p_le_bar")),
           "day_boot": _cmp(r["day_boot"], pub["day_boot"], ("reps", "p5", "p10", "p95", "p_le_bar")),
           "values": _cmp({f"A_{k}": v for k, v in r["values_ref"].items()} | {f"B_{k}": v for k, v in r["values_new"].items()},
                          {f"A_{k}": v for k, v in pub_values(pub, "A").items()} | {f"B_{k}": v for k, v in pub_values(pub, "B").items()},
                          [f"A_{k}" for k in r["values_ref"]] + [f"B_{k}" for k in r["values_new"]], tol=1e-9)}
    dec = udt.filter(pl.col("half") == "B").sort("symbol", "day")
    out = {"rows": rows, "trait": chk, "got": {k: r.get(k) for k in ("units", "rho", "p_decisive", "p_analytic")},
           "pass": bool(rows["pass"] and all(v["pass"] for v in chk.values()))}
    C.write_json("repro_cspot.json", out)
    C.write_json("frozen_cspot.json", {"cspot_december_udt": [[s, int(dd), float(ss), int(nn)] for s, dd, ss, nn in dec.select("symbol", "day", "s", "n").iter_rows()],
                                       "cspot_december_means": r["values_new"]})
    return out


def pub_values(pub: dict, part: str) -> dict:
    return pub["values"][part]


# ============================================================================ dry runs of the forward-only code paths
def _frame_equal(a: pl.DataFrame, b: pl.DataFrame, keys: list[str]) -> dict:
    a, b = a.sort(keys), b.sort(keys)
    cols = [c for c in a.columns if c in b.columns]
    eq = bool(a.height == b.height and a.select(cols).equals(b.select(cols), null_equal=True))
    return {"rows": a.height, "rows_ref": b.height, "columns": cols, "equal": eq, "pass": eq}


def dryrun() -> dict:
    """The two forward-only paths that the reproductions above do not execute, run on pre-registration data:
    (1) fwdrep.extract.build_day on 2026-12-28 (linear TradFi at COSTAUD's read time, spot at COSTREP's) equals COSTAUD's c3
        and COSTREP's s3 day files restricted to the frozen symbols;
    (2) fwdrep.wick.markgap_part on RISKTRT's December window (entries 2026-12-01 .. 12-26 03:00) against the frozen
        October-November shares returns RISKTRT's rho exactly (bootstrap in symbol order)."""
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costrep import common as CR
    from ai_trader.research.forward_tests import _flow_lake
    from ai_trader.research.fwdrep import extract as X
    from ai_trader.research.fwdrep import wick as WK
    from ai_trader.research.repl2b import common as RC2
    from ai_trader.research.repl2b import wick as W

    day = datetime(2026, 12, 28, tzinfo=UTC).date()
    od = C.OUT / "dryrun"
    for f in od.glob("*/*.parquet") if od.is_dir() else []:
        f.unlink()
    lake = _flow_lake(None, X.DUCK_MB)
    lake.con.execute("SET threads = 1")
    rt = X.build_day(lake, day, "linear", C.TF_SYMBOLS, od / "tf3", CA.AS_OF)
    rs = X.build_day(lake, day, "spot", C.SPOT_PAIRS, od / "s3", CR.AS_OF)
    del lake
    keys = ["symbol", "ms"]
    mine_t = pl.read_parquet(od / "tf3" / f"{day.isoformat()}.parquet")
    ref_t = pl.read_parquet(CA.C3 / f"{day.isoformat()}.parquet").filter(pl.col("symbol").is_in(list(C.TF_SYMBOLS)))
    mine_s = pl.read_parquet(od / "s3" / f"{day.isoformat()}.parquet")
    ref_s = pl.read_parquet(CR.S3C / f"{day.isoformat()}.parquet").filter(pl.col("symbol").is_in(list(C.SPOT_PAIRS)))
    ex_t = {**_frame_equal(mine_t, ref_t, keys), "build": rt}
    ex_s = {**_frame_equal(mine_s, ref_s, keys), "build": rs}
    del mine_t, ref_t, mine_s, ref_s

    fz = json.loads(C.FROZEN_JSON.read_text(encoding="utf-8"))
    ref = {s: {"share": v["share_oct_nov"], "n": v["n_oct_nov"]} for s, v in fz["markgap_december"].items()}
    units, _ = WK.build_window(W.AS_OF, RC2.utc(2026, 11, 20), RC2.utc(2026, 11, 20), symbols=fz["wick_universe"])
    y = units.filter(pl.col("t") >= C.ms(datetime(2026, 12, 1, tzinfo=UTC)))
    mp = WK.markgap_part(y, ref)
    pub = json.loads(RISKTRT_MG.read_text(encoding="utf-8"))["crypto"]
    wr = C.load_json("repro_wick_markgap.json")["markgap"]["sorted_order_boot"]
    mg = {"coins": mp.get("coins"), "rho": mp.get("rho"), "p10": mp.get("p10"), "p_le03": mp.get("p_le03"),
          "rho_diff": abs(mp["rho"] - pub["rho"]) if mp.get("rho") is not None else None,
          "p10_vs_sorted_order_repro": abs(mp["p10"] - wr["p10"]) if mp.get("p10") is not None else None}
    mg["pass"] = bool(mp.get("coins") == pub["coins"] and mg["rho_diff"] is not None and mg["rho_diff"] < TOL and mg["p10_vs_sorted_order_repro"] < TOL)
    out = {"extract_tf": ex_t, "extract_spot": ex_s, "markgap_part": mg}
    C.write_json("repro_dryrun.json", out)
    return out


# ============================================================================ freeze / pins
def freeze() -> dict:
    parts = {k: C.load_json(f"repro_{k}.json") for k in ("wick_markgap", "tfpeg", "cspot", "dryrun")}
    if any(v is None for v in parts.values()):
        raise SystemExit(f"missing reproduction parts: {[k for k, v in parts.items() if v is None]}")
    dry = parts["dryrun"]
    rep = {"label": "reproductions on pre-registration data (not results; no result row)", "written": datetime.now(UTC),
           "wick": parts["wick_markgap"]["wick"], "markgap": parts["wick_markgap"]["markgap"], "tfpeg": parts["tfpeg"], "cspot": parts["cspot"],
           "dryrun": dry}
    rep["markgap"]["pass"] = bool(rep["markgap"]["pass"] and dry["markgap_part"]["pass"])
    rep["tfpeg"]["pass"] = bool(rep["tfpeg"]["pass"] and dry["extract_tf"]["pass"])
    rep["cspot"]["pass"] = bool(rep["cspot"]["pass"] and dry["extract_spot"]["pass"])
    rep["pass_all"] = bool(all(rep[k]["pass"] for k in ("wick", "markgap", "tfpeg", "cspot")))
    fz = {"block": "FWDREP", "label": "reference data from the pre-registration reproductions (not results)", "written": datetime.now(UTC).isoformat()}
    for k in ("wick_markgap", "tfpeg", "cspot"):
        fz.update(C.load_json(f"frozen_{k}.json"))
    C.FROZEN_JSON.write_text(json.dumps(C.jsonable(fz), indent=1, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    C.write_json("repro.json", rep)
    return {k: rep[k]["pass"] for k in ("wick", "markgap", "tfpeg", "cspot")} | {"pass_all": rep["pass_all"]}


def pins() -> dict:
    p = C.current_pins()
    if p["frozen_json"] is None:
        raise SystemExit("write FWDREP_frozen.json first (repro freeze)")
    C.PINS_JSON.write_text(json.dumps(p, indent=1) + "\n", encoding="utf-8", newline="\n")
    return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"wick": wick_markgap, "tfpeg": tfpeg, "cspot": cspot, "dryrun": dryrun, "freeze": freeze, "pins": pins}.get(cmd)
    if fn is None:
        raise SystemExit("usage: python -m ai_trader.research.fwdrep.repro wick|tfpeg|cspot|dryrun|freeze|pins")
    print(json.dumps(C.jsonable(fn()), indent=1, default=str)[:6000])
