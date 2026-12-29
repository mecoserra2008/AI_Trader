"""H-FWDREP-TFPEG and H-FWDREP-CSPOT: forward replications of H-REP-TFPEG and H-REP-COST-SPOT (COSTREP) on January 2027.

Measurement: COSTAUD's frozen 3 s simulator (costaud.measure.load_sym / arrays / sym_meta / grid_idx / peg_rows / taker_rows)
on the 3 s caches that fwdrep.extract copies out of the lake each day (data/research/fwdrep/tf3 and s3, COSTAUD's c3 format):

- TFPEG: the 35 TradFi perps; decisions every 15 minutes on the UTC clock at a usable 3 s candle (decision time t = that
  candle's close); a pegged PostOnly entry REPEG at the touch for 15 minutes, fill on a print strictly through the limit,
  otherwise a taker chase plus the TradFi fee gap 2.75 bp; USD 100; tick = the latest lake instruments snapshot known at t
  (repl2b.pegf.instruments_history). Cost in bp beyond the decision mid, side rows with a finite cost.
- CSPOT: the 20 spot pairs; the same decisions; taker at the next candle, two-sided slip at USD 100 (taker_rows 'slip').

Halves by decision time: A = [2027-01-01, 2027-01-16), B = [2027-01-16, 2027-02-01).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name fwdrep_cost -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.fwdrep.cost read          # refuses before 2027-02-03
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.fwdrep import common as C

Q_USD = 100.0
FEE_GAP_TF = 2.75                 # COSTAUD: TAKER_BPS['tradfi'] - MAKER_BPS['tradfi']
PEG_SLIP = 1.3                    # the engine's peg slip (risk.yaml live_small.entry.slip_bps)
TF_MIN_ROWS = 200                 # finite side rows per symbol and half (a symbol counts in the order test)
TF_MIN_SYMBOLS = 20               # symbols with >= TF_MIN_ROWS per half, else the half is data-short
TF_MIN_GROUP = 5                  # symbols of each frozen group per half for the order test
MIN_DAYS = 8                      # UTC days with rows per half
SPOT_MIN = 200                    # finite taker decisions per pair, in December and in the half
SPOT_MIN_PAIRS = 15
SPOT_BAR = 0.5                    # Spearman bar (IDEATION-7 REP-CSPOT-F: H0 rho <= 0.5)
LEVEL = 0.05
MS_D = 86_400_000


def halves(t_ms, split_ms: int, start_ms: int, end_ms: int) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    h = np.full(len(t), "", dtype=object)
    h[(t >= start_ms) & (t < split_ms)] = "A"
    h[(t >= split_ms) & (t < end_ms)] = "B"
    return h


# ============================================================================ measurement (frozen COSTAUD functions)
def tf_symbol(sym: str, files: list, start: datetime, end: datetime, inst: pl.DataFrame) -> pl.DataFrame | None:
    """One TradFi perp's 15-minute pegged entries, exactly as costaud.measure.run_symbol builds its TradFi peg rows."""
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym, start, end, files)
    if d.height == 0:
        return None
    a = M.arrays(d)
    del d
    ms_ = a["ms"]
    _stype, tick = M.sym_meta(inst, sym, ms_)
    dec = M.grid_idx(ms_, CA.GRID_C)
    dec = dec[a["usable"][dec]]
    if len(dec) == 0:
        return None
    P = M.peg_rows(a, dec, tick[dec], np.full(len(dec), Q_USD), False, FEE_GAP_TF)
    tmap = dict(zip(dec.tolist(), (ms_[dec] + CA.S3).tolist(), strict=True))
    return P.with_columns(pl.lit(sym).alias("symbol"), pl.col("i").replace_strict(tmap, return_dtype=pl.Int64).alias("t"))


def tf_rows(files: list, start: datetime, end: datetime, inst: pl.DataFrame, symbols=C.TF_SYMBOLS) -> pl.DataFrame:
    out = []
    for s in symbols:
        P = tf_symbol(s, files, start, end, inst)
        if P is not None and P.height:
            out.append(P.select("symbol", "i", "t", "side", "filled", "w", "cost"))
        gc.collect()
    return pl.concat(out, how="vertical_relaxed") if out else pl.DataFrame(schema={"symbol": pl.Utf8, "i": pl.Int64, "t": pl.Int64, "side": pl.Int8,
                                                                                   "filled": pl.Boolean, "w": pl.Int32, "cost": pl.Float64})


def spot_symbol(sym: str, files: list, start: datetime, end: datetime) -> pl.DataFrame | None:
    """One spot pair's 15-minute taker decisions, exactly as costrep.spot.run_symbol builds them."""
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud import measure as M

    d = M.load_sym(sym, start, end, files)
    if d.height == 0:
        return None
    a = M.arrays(d)
    del d
    ms_ = a["ms"]
    dec = M.grid_idx(ms_, 300)
    dec = dec[a["usable"][dec]]
    if len(dec) == 0:
        return None
    tk = M.taker_rows(a, dec, np.full(len(dec), Q_USD), False)
    return pl.DataFrame({"symbol": sym, "t": ms_[dec] + CA.S3, "i": dec, "slip": tk["slip"]})


def spot_rows(files: list, start: datetime, end: datetime, pairs=C.SPOT_PAIRS) -> pl.DataFrame:
    out = []
    for s in pairs:
        T = spot_symbol(s, files, start, end)
        if T is not None and T.height:
            out.append(T)
        gc.collect()
    return pl.concat(out, how="vertical_relaxed") if out else pl.DataFrame(schema={"symbol": pl.Utf8, "t": pl.Int64, "i": pl.Int64, "slip": pl.Float64})


# ============================================================================ H-FWDREP-TFPEG statistics
def _fin(c: str) -> pl.Expr:
    return pl.col(c).is_not_null() & pl.col(c).is_not_nan()


def tf_half(g: pl.DataFrame, groups: dict) -> dict:
    """Level: two-way (UTC day x symbol) clustered mean of the side rows' cost, t against 1.3 bp with min(G) - 1 df.
    Order: Welch t across symbols, mean of the 'dear' group's per-symbol means minus the 'cheap' group's (symbols with
    >= TF_MIN_ROWS finite side rows)."""
    from scipy.stats import ttest_ind

    from ai_trader.research.costaud import common as CA

    r = CA.t_test(CA.cluster2_mean(g["cost"].to_numpy(), g["day"].to_numpy(), g["symbol"].to_numpy()), PEG_SLIP) if g.height else {"n": 0}
    per = g.group_by("symbol").agg(pl.len().alias("n"), pl.col("cost").mean().alias("mean"), pl.col("filled").cast(pl.Float64).mean().alias("fill")).sort("symbol")
    ok = per.filter(pl.col("n") >= TF_MIN_ROWS)
    m = dict(zip(ok["symbol"].to_list(), ok["mean"].to_list(), strict=True))
    cheap = np.array([m[s] for s in groups["cheap"] if s in m])
    dear = np.array([m[s] for s in groups["dear"] if s in m])
    days = int(g["day"].n_unique()) if g.height else 0
    out = {"level": r, "median": float(g["cost"].median()) if g.height else None, "fill": float(g["filled"].cast(pl.Float64).mean()) if g.height else None,
           "days": days, "symbols_ok": ok.height, "n_cheap": len(cheap), "n_dear": len(dear),
           "per_symbol": per.to_dicts()}
    if ok.height < TF_MIN_SYMBOLS or days < MIN_DAYS or len(cheap) < TF_MIN_GROUP or len(dear) < TF_MIN_GROUP or r.get("p_gt") is None:
        return {**out, "data_short": True}
    gt = ttest_ind(dear, cheap, equal_var=False, alternative="greater")
    lt = ttest_ind(dear, cheap, equal_var=False, alternative="less")
    out["order"] = {"cheap_mean": float(cheap.mean()), "dear_mean": float(dear.mean()), "diff": float(dear.mean() - cheap.mean()),
                    "t": float(gt.statistic), "p_gt": float(gt.pvalue), "p_lt": float(lt.pvalue)}
    out["p_half"] = max(r["p_gt"], out["order"]["p_gt"])
    out["pass"] = bool(r["p_gt"] < LEVEL and out["order"]["p_gt"] < LEVEL)
    out["fail"] = bool(r["p_lt"] < LEVEL or out["order"]["p_lt"] < LEVEL)
    return {**out, "data_short": False}


def tf_stats(P: pl.DataFrame, groups: dict, split_ms: int, start_ms: int, end_ms: int) -> dict:
    d = P.filter(_fin("cost"))
    d = d.with_columns(pl.Series("half", halves(d["t"].to_numpy(), split_ms, start_ms, end_ms)), (pl.col("t") // MS_D).alias("day"))
    hs = {h: tf_half(d.filter(pl.col("half") == h), groups) for h in ("A", "B")}
    short = any(hs[h]["data_short"] for h in hs)
    return {"halves": hs, "data_short": short, "p_decisive": None if short else max(hs[h]["p_half"] for h in hs),
            "p_analytic": None if short else max(hs[h]["p_half"] for h in hs)}


def tf_verdict(r: dict, p_adj: float | None) -> str:
    if r["data_short"]:
        return "inconclusive"
    if any(r["halves"][h]["fail"] for h in ("A", "B")):
        return "contradicts"
    if all(r["halves"][h]["pass"] for h in ("A", "B")) and p_adj is not None and p_adj < LEVEL:
        return "supports"
    return "inconclusive"


# ============================================================================ H-FWDREP-CSPOT statistics
def unit_day(T: pl.DataFrame, split_ms: int, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Per (symbol, half, UTC day): sum s and count n of the finite two-sided taker slip."""
    d = T.filter(_fin("slip"))
    d = d.with_columns(pl.Series("half", halves(d["t"].to_numpy(), split_ms, start_ms, end_ms)), (pl.col("t") // MS_D).alias("day"))
    return d.filter(pl.col("half") != "").group_by("symbol", "half", "day").agg(pl.col("slip").sum().alias("s"), pl.len().alias("n")).sort("symbol", "half", "day")


def _matrices(udt: pl.DataFrame, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    days = np.unique(udt["day"].to_numpy())
    ki = {u: i for i, u in enumerate(keys)}
    di = {int(d): j for j, d in enumerate(days)}
    S = np.zeros((len(keys), len(days)))
    N = np.zeros((len(keys), len(days)))
    g = udt.filter(pl.col("symbol").is_in(keys))
    if g.height:
        r = np.array([ki[u] for u in g["symbol"].to_list()], np.int64)
        c = np.array([di[int(x)] for x in g["day"].to_list()], np.int64)
        np.add.at(S, (r, c), g["s"].to_numpy().astype(float))
        np.add.at(N, (r, c), g["n"].to_numpy().astype(float))
    return S, N


def trait(ref: pl.DataFrame, new: pl.DataFrame, bar: float, min_n: int = SPOT_MIN) -> dict:
    """COSTTRT's trait statistic (costtrt.common) between a reference table and a new table (columns symbol, day, s, n):
    rho = Spearman of the per-pair means; pair bootstrap (10,000, seed 20261229) and day bootstrap (2,000; days resampled
    within each table, seeds 20261230 / 20261231); p = (1 + #{rho* <= bar}) / (1 + reps) each, decisive p = the larger;
    analytic companion: Fisher z (Bonett-Wright) p of rho > bar."""
    from ai_trader.research.costtrt import common as TT

    na = ref.group_by("symbol").agg(pl.col("s").sum(), pl.col("n").sum())
    nb = new.group_by("symbol").agg(pl.col("s").sum(), pl.col("n").sum())
    ea = set(na.filter(pl.col("n") >= min_n)["symbol"].to_list())
    eb = set(nb.filter(pl.col("n") >= min_n)["symbol"].to_list())
    units = sorted(ea & eb)
    if len(units) < SPOT_MIN_PAIRS:
        return {"units": len(units), "data_short": True}
    ma = {s: v / n for s, v, n in na.iter_rows()}
    mb = {s: v / n for s, v, n in nb.iter_rows()}
    a = np.array([ma[u] for u in units])
    b = np.array([mb[u] for u in units])
    rho = TT.rank_rho(a, b)
    ub = TT.boot_summary(TT.unit_boot(a, b), bar)
    SA, NA = _matrices(ref, units)
    SB, NB = _matrices(new, units)
    db = TT.boot_summary(TT.rho_draws(TT.day_draws_means(SA, NA, seed=C.SEED + 1), TT.day_draws_means(SB, NB, seed=C.SEED + 2)), bar)
    p = max(ub["p_le_bar"], db["p_le_bar"])
    return {"units": len(units), "unit_list": units, "rho": rho, "unit_boot": ub, "day_boot": db, "p_decisive": p,
            "p_analytic": C.fisher_p_gt(rho, len(units), bar), "bar": bar,
            "pass": bool(rho >= bar and p < LEVEL), "fail": bool(ub["p95"] < bar and db["p95"] < bar),
            "values_ref": dict(zip(units, a.tolist(), strict=True)), "values_new": dict(zip(units, b.tolist(), strict=True)), "data_short": False}


def spot_stats(ref: pl.DataFrame, udt: pl.DataFrame) -> dict:
    hs = {h: trait(ref, udt.filter(pl.col("half") == h).drop("half"), SPOT_BAR) for h in ("A", "B")}
    short = any(hs[h]["data_short"] for h in hs)
    return {"halves": hs, "data_short": short, "p_decisive": None if short else max(hs[h]["p_decisive"] for h in hs),
            "p_analytic": None if short else max(hs[h]["p_analytic"] for h in hs)}


def spot_verdict(r: dict, p_adj: float | None) -> str:
    if r["data_short"]:
        return "inconclusive"
    if any(r["halves"][h]["fail"] for h in ("A", "B")):
        return "contradicts"
    if all(r["halves"][h]["rho"] >= SPOT_BAR for h in ("A", "B")) and p_adj is not None and p_adj < LEVEL:
        return "supports"
    return "inconclusive"


def ref_table(fz: dict) -> pl.DataFrame:
    rows = fz["cspot_december_udt"]
    return pl.DataFrame({"symbol": [r[0] for r in rows], "day": [int(r[1]) for r in rows], "s": [float(r[2]) for r in rows], "n": [int(r[3]) for r in rows]})


# ============================================================================ the read (once, on or after 2027-02-03)
def jan_files(d) -> list:
    return sorted(f for f in d.glob("2027-01-*.parquet"))


def read(today: date | None = None) -> dict:
    from ai_trader.research.repl2b import pegf

    C.check_date(C.HID_TFPEG, C.COST_READ, today)
    C.check_pins(C.HID_TFPEG)
    C.check_repro(C.HID_TFPEG, "tfpeg")
    C.check_repro(C.HID_CSPOT, "cspot")
    fz = C.frozen()
    tf_files, sp_files = jan_files(C.TF3), jan_files(C.S3)
    if not tf_files or not sp_files:
        C.refuse(C.HID_TFPEG, f"no January 2027 cache files (tf3 {len(tf_files)}, s3 {len(sp_files)}): was the fwdrep_x loop running?")
    days = [date.fromisoformat(f.stem) for f in tf_files]
    inst = pegf.instruments_history(days)
    split, s0, s1 = C.ms(C.COST_SPLIT), C.ms(C.JAN1), C.ms(C.FEB1)
    P = tf_rows(tf_files, C.JAN1, C.FEB1, inst)
    tf = tf_stats(P, fz["tfpeg_groups"], split, s0, s1)
    del P
    gc.collect()
    T = spot_rows(sp_files, C.JAN1, C.FEB1)
    sp = spot_stats(ref_table(fz), unit_day(T, split, s0, s1))
    h = C.holm({C.HID_TFPEG: tf["p_decisive"], C.HID_CSPOT: sp["p_decisive"]})
    res = {"read_at": datetime.now(UTC), "tf3_days": [f.stem for f in tf_files], "s3_days": [f.stem for f in sp_files],
           C.HID_TFPEG: {**tf, "p_holm": h.get(C.HID_TFPEG), "verdict": tf_verdict(tf, h.get(C.HID_TFPEG))},
           C.HID_CSPOT: {**sp, "p_holm": h.get(C.HID_CSPOT), "verdict": spot_verdict(sp, h.get(C.HID_CSPOT))}}
    C.write_json("res_cost.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd != "read":
        raise SystemExit("usage: python -m ai_trader.research.fwdrep.cost read")
    r = read()
    print(json.dumps(C.jsonable({k: (v["verdict"] if isinstance(v, dict) and "verdict" in v else v) for k, v in r.items()}), indent=1))
