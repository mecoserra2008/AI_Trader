"""TFRISK tests (block TFRISK in research/hypotheses.yaml): AUD-SIG-TFSESS, AUD-CORR-TF, AUD-D3-TFPX.

RB-1: refuses to start unless every premise output (data/research/tfrisk/premise_*.json) exists with every check passed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.run [tfsess corr d3]
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

PREMISE = ("comparator", "proxy", "counts", "sanity", "power")


def rb1() -> None:
    for p in PREMISE:
        if not C.exists(f"premise_{p}.json"):
            raise SystemExit(f"RB-1: premise_{p}.json missing")
        bad = [k for k, v in (C.load(f"premise_{p}.json").get("checks") or {}).items() if not v]
        if bad:
            raise SystemExit(f"RB-1: premise {p} checks failed: {bad}")


def arm_of(sym: str, tf: dict) -> str:
    if sym in DA.COMMODITY:
        return "commodity"
    if tf.get(sym) == "forex":
        return "forex"
    return "stock_etf"


def tfsess() -> dict:
    tf = C.tradfi_types()
    panel = pl.concat([x for x in (DA.tfsess_symbol(s) for s in sorted(tf)) if x.height])
    panel = panel.with_columns(pl.col("symbol").map_elements(lambda s: arm_of(s, tf), return_dtype=pl.Utf8).alias("arm"),
                               (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    out = {"segments": {}, "per_symbol": {}}
    for seg, (lo, hi) in (("IS", DA.IS), ("HO", DA.HO)):
        q = panel.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & pl.col("sig").is_finite())
        res = {}
        for arm in ("stock_etf", "commodity", "forex"):
            a = q.filter(pl.col("arm") == arm)
            for name, sess in (("cash", ["us_cash"]), ("closed", ["closed_weekday", "weekend"]), ("extended", ["extended"]),
                               ("weekend", ["weekend"]), ("closed_weekday", ["closed_weekday"])):
                b = a.filter(pl.col("session").is_in(sess))
                r = ST.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy())
                if name == "cash":
                    res[f"{arm}:{name}"] = ST.tfsess_rule(r, np.log(1.2), np.log(1.5), "up")
                elif name == "closed":
                    res[f"{arm}:{name}"] = ST.tfsess_rule(r, np.log(1.2), np.log(0.67), "down")
                else:
                    res[f"{arm}:{name}"] = {"L": r["L"], "n": r["n"], "floor_mean": r["floor_mean"]}
            all_ = ST.tfsess(a["r"].to_numpy(), a["sig"].to_numpy(), a["cl"].to_numpy(), n_boot=200)
            res[f"{arm}:all_hours"] = {"L": all_["L"], "n": all_["n"], "floor_mean": all_["floor_mean"]}
        out["segments"][seg] = res
        ps = {}
        for (sym, ses), g in q.group_by(["symbol", "session"]):
            r2, s2 = g["r"].to_numpy() ** 2, g["sig"].to_numpy() ** 2
            ps.setdefault(sym, {})[ses] = {"L": ST.log_ratio(r2, s2), "n": g.height}
        out["per_symbol"][seg] = ps
    C.save("res_tfsess.json", out)
    return out


def corr() -> dict:
    btc = DA.btc_closes()
    origins = np.arange(DA.CORR_A[0], DA.END, C.DAY, dtype=np.int64)
    frames = {s: DA.corr_symbol(s, btc, origins) for s in DA.CRYPTO_LINKED + DA.CORR_CONTROL}
    out = {"parts": {}, "control": {}, "per_symbol": {}}
    for part, (lo, hi) in (("A", DA.CORR_A), ("B", DA.CORR_B)):
        for arm, syms in (("crypto_linked", DA.CRYPTO_LINKED), ("control", DA.CORR_CONTROL)):
            d = pl.concat([frames[s] for s in syms]).filter((pl.col("origin") >= lo) & (pl.col("origin") < hi)).drop_nulls(["rho_live", "rho_cash"])
            d = d.with_columns((pl.col("rho_cash") - pl.col("rho_live")).alias("d"))
            r = ST.corr_rule((d["origin"] // C.DAY).to_numpy(), d["d"].to_numpy())
            r["symbols"] = sorted(d["symbol"].unique().to_list())
            r["median_rho_live"] = float(d["rho_live"].median()) if d.height else None
            r["median_rho_cash"] = float(d["rho_cash"].median()) if d.height else None
            r["share_live_gt_0.7"] = float((d["rho_live"] > 0.7).mean()) if d.height else None
            r["share_cash_gt_0.7"] = float((d["rho_cash"] > 0.7).mean()) if d.height else None
            (out["parts"] if arm == "crypto_linked" else out["control"])[part] = r
            for s in syms:
                x = d.filter(pl.col("symbol") == s)
                if x.height:
                    out["per_symbol"].setdefault(part, {})[s] = {"n": x.height, "median_d": float(x["d"].median()),
                                                                 "median_live": float(x["rho_live"].median()), "median_cash": float(x["rho_cash"].median())}
    C.save("res_corr.json", out)
    return out


def d3() -> dict:
    cnt = C.load("premise_counts.json")
    syms = cnt["d3_flow_symbols"]
    m1 = DA.flow_minutes(syms)
    bs = DA.btc_state().filter(pl.col("ok")).select("bin_ms", pl.col("elevated").alias("btc_el"))
    rows = []
    for s in syms:
        j = DA.tradfi_jumps(m1, s)
        if j.height:
            rows.append(j.filter(pl.col("ok")).join(bs, on="bin_ms", how="inner"))
    p = pl.concat(rows)
    bins = p["bin_ms"].to_numpy().astype(np.int64)
    p = p.with_columns(pl.Series("cell", DA.cell_how(bins)), pl.Series("sday", bins // C.DAY))
    out = {"parts": {}, "crypto_arm": {}}
    linked = set(DA.CRYPTO_LINKED + DA.CRYPTO_LINKED_EXTRA)
    for part, (lo, hi) in (("A", DA.D3_A), ("B", DA.D3_B)):
        q = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi))
        for arm, keep in (("non_crypto", False), ("crypto_linked", True)):
            a = q.filter(pl.col("symbol").is_in(list(linked)) == keep)
            sc = DA.sym_code(a["symbol"].to_numpy())
            y, el = a["y"].to_numpy().astype(bool), a["btc_el"].to_numpy().astype(bool)
            strata = sc * 1000 + a["cell"].to_numpy()                 # symbol x session class x UTC hour
            cl = sc * 100000 + a["sday"].to_numpy()                      # symbol-day clusters
            r = ST.d3_rule(y, el, strata, cl)
            r["symbols"] = int(len(np.unique(sc)))
            (out["parts"] if arm == "non_crypto" else out["crypto_arm"])[part] = r
    C.save("res_d3.json", out)
    return out


RUN = {"tfsess": tfsess, "corr": corr, "d3": d3}

if __name__ == "__main__":
    rb1()
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        RUN[name]()
        C.log(name, "done", f"{time.time() - t0:.0f}s")
