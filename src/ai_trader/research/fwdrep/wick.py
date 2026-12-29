"""H-FWDREP-WICK and H-FWDREP-MARKGAP: forward replications of H-MEC-WICK (REPL-2b) and H-TRT-MARKGAP (RISKTRT) on the
1h stop units of January and February 2027.

Units: REPL-2b's frozen unit pass (repl2b.wick.units_ext = readaud.mark.units plus the outcome closes), on lake 1h last
and mark bars (Lake.read_asof), exactly as repl2b.wick.build except that the bars are read from FWD_START (2026-12-20)
instead of 2026-09-20 / 2026-10-01. A unit's entries, sigma and path depend only on the 168 bars before the entry and the
76 after it, so every entry from 2027-01-01 is unchanged (fwdrep.repro checks this start invariance on December).
Entry at every 1h close E, stop E exp(-/+ k sigma_1h), k in {1.5, 2.5, 4}, long and short, sigma_1h = sd of the previous
168 hourly last log returns (>= 120 finite), path bars i+1 .. i+72 plus 4 more bars on disk; fl / fm = first bar whose
last / mark extreme crosses the stop.

Universe: the crypto symbols of the frozen reproduction (FWDREP_frozen.json 'wick_universe'); MARKGAP: the 55 coins of
H-TRT-MARKGAP with their frozen December shares ('markgap_december').

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.fwdrep.wick read   # refuses before 2027-03-05
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fwdrep import common as C

FWD_START = datetime(2026, 12, 20, tzinfo=UTC)
MIN_GROUP = 30            # last-only and both units per part (H-MEC-WICK's minimum)
MIN_DAYS = 15             # distinct UTC crossing days per part
MG_MIN_UNITS = 100        # units per coin and part (H-TRT-MARKGAP's minimum)
MG_MIN_COINS = 30         # eligible coins per part
MG_RHO_MIN, MG_RHO_LB = 0.5, 0.3
LEVEL_WICK = 0.05
LEVEL_MARKGAP = 0.10      # H-TRT-MARKGAP's rule is a 10th-percentile bound
COVER = 0.80              # share of the universe whose last and mark bars reach WICK_LAST_BAR at the read


def classify(df: pl.DataFrame, types: dict[str, str]) -> pl.DataFrame:
    """The columns repl2b.wick.build adds to the raw units (copied unchanged)."""
    from ai_trader.research.readaud import common as RC

    df = df.with_columns(pl.col("symbol").map_elements(lambda s: "tradfi" if RC.is_tradfi(s, types) else "crypto", return_dtype=pl.Utf8).alias("cls"),
                         (pl.col("fl") != pl.col("fm")).alias("dis"))
    lg = pl.col("side") == "long"
    return df.with_columns(
        pl.when((pl.col("fl") > 0) & ((pl.col("fm") == 0) | (pl.col("fm") > pl.col("fl")))).then(pl.lit("last_only"))
          .when((pl.col("fl") > 0) & (pl.col("fm") == pl.col("fl"))).then(pl.lit("both"))
          .when((pl.col("fm") > 0) & ((pl.col("fl") == 0) | (pl.col("fl") > pl.col("fm")))).then(pl.lit("mark_first"))
          .otherwise(pl.lit("none")).alias("ctype"),
        pl.when(lg).then(pl.col("c0") > pl.col("stop")).otherwise(pl.col("c0") < pl.col("stop")).alias("safe0"),
        pl.when(lg).then(pl.col("c1") > pl.col("stop")).otherwise(pl.col("c1") < pl.col("stop")).alias("safe1"),
        pl.when(lg).then(pl.col("c4") > pl.col("stop")).otherwise(pl.col("c4") < pl.col("stop")).alias("safe4"),
        pl.when(lg).then((pl.col("stop") / pl.col("c4")).log() / pl.col("sig")).otherwise((pl.col("c4") / pl.col("stop")).log() / pl.col("sig")).alias("r_stop_vs_hold4"),
    )


def build_window(as_of: datetime, last_start: datetime, mark_start: datetime, symbols: list[str] | None = None) -> tuple[pl.DataFrame, dict]:
    """repl2b.wick.build with explicit read starts (and an optional symbol list): (units, coverage). coverage maps each
    symbol to the last event_ts (ms) of its last and mark bars as known at as_of."""
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.repl2b import wick as W

    types = RC.lake_symbol_types(as_of)
    last = RC.lake_bars("last", symbols, last_start, as_of=as_of)
    mark = RC.lake_bars("mark", symbols, mark_start, as_of=as_of)
    cov = {}
    rows = []
    for (sym,), gm in mark.group_by(["symbol"]):
        gl = last.filter(pl.col("symbol") == sym)
        if gl.height == 0:
            continue
        cov[sym] = {"last": int(gl["event_ts"].dt.epoch("ms").max()), "mark": int(gm["event_ts"].dt.epoch("ms").max())}
        rows += W.units_ext(sym, gl.select("event_ts", "close", "high", "low"), gm.select("event_ts", "close", "high", "low"))
    del last, mark
    df = pl.DataFrame(rows, infer_schema_length=None)
    del rows
    return classify(df, types), cov


def coverage_share(cov: dict, universe: list[str], last_bar_ms: int) -> float:
    ok = sum(1 for s in universe if s in cov and cov[s]["last"] >= last_bar_ms and cov[s]["mark"] >= last_bar_ms)
    return ok / max(len(universe), 1)


# ============================================================================ H-FWDREP-WICK
def wick_part(y: pl.DataFrame) -> dict:
    from ai_trader.research.repl2b import common as RC2
    from ai_trader.research.repl2b import wick as W

    lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
    days = int(pl.concat([lo["t_cross"], bo["t_cross"]]).drop_nulls().cast(pl.Int64).__floordiv__(RC2.DAY).n_unique()) if (lo.height + bo.height) else 0
    base = {"n_last_only": lo.height, "n_both": bo.height, "crossing_days": days, "symbols": y["symbol"].n_unique()}
    if lo.height < MIN_GROUP or bo.height < MIN_GROUP or days < MIN_DAYS:
        return {**base, "data_short": True}
    r = W.delta_stats(lo, bo, "safe1")
    return {**base, **r, "data_short": False,
            "desc_plus4h": {k: v for k, v in W.delta_stats(lo, bo, "safe4").items() if k in ("p_last_only", "p_both", "delta", "lb95", "ub95")},
            "desc_by_k": {str(k): {"p_last_only": float(lo.filter(pl.col("k") == k)["safe1"].mean()) if lo.filter(pl.col("k") == k).height else None,
                                   "p_both": float(bo.filter(pl.col("k") == k)["safe1"].mean()) if bo.filter(pl.col("k") == k).height else None}
                          for k in W.KS}}


def wick_parts(units: pl.DataFrame, universe: list[str], parts: dict) -> dict:
    x = units.filter(pl.col("symbol").is_in(universe))
    return {name: wick_part(x.filter((pl.col("t") >= C.ms(a)) & (pl.col("t") < C.ms(b)))) for name, (a, b) in parts.items()}


def wick_decisive(parts: dict) -> tuple[float | None, float | None]:
    if any(p.get("data_short") for p in parts.values()):
        return None, None
    return max(p["p_reg"] for p in parts.values()), max(p["p_analytic"] for p in parts.values())


def wick_verdict(parts: dict, p_adj: float | None) -> str:
    if any(p.get("data_short") for p in parts.values()):
        return "inconclusive"
    if any(p["p_opp"] < C.ALPHA for p in parts.values()):
        return "contradicts"
    if all(p["p_reg"] < C.ALPHA for p in parts.values()) and p_adj is not None and p_adj < LEVEL_WICK:
        return "supports"
    return "inconclusive"


# ============================================================================ H-FWDREP-MARKGAP
def markgap_part(y: pl.DataFrame, ref: dict[str, dict]) -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.repl2b import common as RC2

    g = (y.filter(pl.col("symbol").is_in(list(ref))).group_by("symbol").agg(pl.len().alias("n"), pl.col("dis").mean().alias("share"))
         .filter(pl.col("n") >= MG_MIN_UNITS).sort("symbol"))
    base = {"coins": g.height}
    if g.height < MG_MIN_COINS:
        return {**base, "data_short": True}
    a = np.array([ref[s]["share"] for s in g["symbol"].to_list()])
    r = CC.spearman_boot(a, g["share"].to_numpy())
    r["p_analytic"] = RC2.fisher_z_p(r["rho"], r["n"], MG_RHO_LB)
    r["pass"] = bool(r["rho"] >= MG_RHO_MIN and r["p10"] > MG_RHO_LB)
    r["fail"] = bool(r["p95"] < MG_RHO_MIN)
    r["share_median"] = float(g["share"].median())
    r["top5"] = g.sort("share", descending=True).head(5).select("symbol", "share", "n").to_dicts()
    return {**base, **r, "data_short": False}


def markgap_parts(units: pl.DataFrame, ref: dict[str, dict], parts: dict) -> dict:
    return {name: markgap_part(units.filter((pl.col("t") >= C.ms(a)) & (pl.col("t") < C.ms(b))), ref) for name, (a, b) in parts.items()}


def markgap_decisive(parts: dict) -> tuple[float | None, float | None]:
    if any(p.get("data_short") for p in parts.values()):
        return None, None
    return max(p["p_le03"] for p in parts.values()), max(p["p_analytic"] for p in parts.values())


def markgap_verdict(parts: dict, p_adj: float | None) -> str:
    if any(p.get("data_short") for p in parts.values()):
        return "inconclusive"
    if any(p["fail"] for p in parts.values()):
        return "contradicts"
    if all(p["pass"] for p in parts.values()) and p_adj is not None and p_adj < LEVEL_MARKGAP:
        return "supports"
    return "inconclusive"


# ============================================================================ the read (once, on or after 2027-03-05)
def read(today=None, as_of: datetime | None = None) -> dict:
    C.check_date(C.HID_WICK, C.WICK_READ, today)
    C.check_pins(C.HID_WICK)
    C.check_repro(C.HID_WICK, "wick")
    C.check_repro(C.HID_MARKGAP, "markgap")
    as_of = as_of or datetime.now(UTC)
    fz = C.frozen()
    universe = fz["wick_universe"]
    ref = fz["markgap_december"]
    units, cov = build_window(as_of, FWD_START, FWD_START, symbols=universe)
    share = coverage_share(cov, universe, C.ms(C.WICK_LAST_BAR))
    if share < COVER:
        C.refuse(C.HID_WICK, f"only {share:.2f} of the universe has last and mark bars through {C.WICK_LAST_BAR.isoformat()} (need {COVER})")
    w = wick_parts(units, universe, C.WICK_PARTS)
    m = markgap_parts(units, ref, C.WICK_PARTS)
    pw, aw = wick_decisive(w)
    pm, am = markgap_decisive(m)
    h = C.holm({C.HID_WICK: pw, C.HID_MARKGAP: pm})
    res = {
        "as_of": as_of, "coverage_share": share, "universe": len(universe),
        C.HID_WICK: {"parts": w, "p_decisive": pw, "p_analytic": aw, "p_holm": h.get(C.HID_WICK), "verdict": wick_verdict(w, h.get(C.HID_WICK))},
        C.HID_MARKGAP: {"parts": m, "p_decisive": pm, "p_analytic": am, "p_holm": h.get(C.HID_MARKGAP), "verdict": markgap_verdict(m, h.get(C.HID_MARKGAP))},
    }
    C.write_json("res_wick_markgap.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd != "read":
        raise SystemExit("usage: python -m ai_trader.research.fwdrep.wick read")
    r = read()
    print(json.dumps(C.jsonable({k: (v["verdict"] if isinstance(v, dict) and "verdict" in v else v) for k, v in r.items()}), indent=1))
