"""STOPTAPE premise step D-STOPTAPE-P (charter v3 PS-1; committed before the registration). Counts, mechanics and
reproductions only: no tape slip value, quantile or share of any registered target is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stoptape_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptape.premise

Writes data/research/stoptape/premise.json. Its `all_pass` gates the registered run (RB-1).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl
import yaml

from ai_trader.research.stoptape import common as C
from ai_trader.research.stoptape import data as D


# ---------------------------------------------------------------------------------------------- (a) comparators
def comparators() -> dict:
    from ai_trader.research.costaud.common import max_loss_usd

    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    tiers = {t["name"]: t for t in risk["live_small"]["tiers"]}
    cfg = {"mid_stop_slip": tiers["mid"]["stop_slip_bps"], "illiquid_stop_slip": tiers["illiquid"]["stop_slip_bps"],
           "mid_cap": tiers["mid"]["notional_cap_usd"], "illiquid_cap": tiers["illiquid"]["notional_cap_usd"],
           "stop_trigger_by": risk["live_small"].get("stop_trigger_by"),
           "max_loss_per_trade_usd": risk["live_small"].get("max_loss_per_trade_usd")}
    cfg_ok = (cfg["mid_stop_slip"] == C.BUDGET[C.MID] and cfg["illiquid_stop_slip"] == C.BUDGET[C.ILL]
              and cfg["mid_cap"] == C.TIER_Q[C.MID] and cfg["illiquid_cap"] == C.TIER_Q[C.ILL])
    # costaud.common.max_loss_usd (the at-risk live.rs port) against the journaled max_loss_usd of live trades
    st = json.loads((C.ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    rows = []
    for t in st.get("trades", []):
        if not t.get("max_loss_usd") or not t.get("qty") or not t.get("first_peg_price"):
            continue
        cls = "tradfi" if t["symbol"] in ("TSLAUSDT", "XAUUSDT") else "crypto"
        v = max_loss_usd(t["qty"], t["first_peg_price"], t["stop"], cls, t["stop_slip_bps"])
        rows.append({"symbol": t["symbol"], "tier": t["tier"], "stop_slip_bps": t["stop_slip_bps"], "journal": t["max_loss_usd"],
                     "port_first_peg": v, "abs_diff": abs(v - t["max_loss_usd"])})
    mid_ok = [r for r in rows if r["tier"] == "mid" and r["abs_diff"] < 1e-6]
    return {"config": cfg, "config_ok": bool(cfg_ok), "max_loss_rows": rows, "mid_trades_reproduced": len(mid_ok),
            "max_loss_ok": len(mid_ok) >= 3,
            "note": "entry = the trade's first peg price (the price live.rs sized at); later re-pegs move the journaled entry"}


def costaud_3s_p99() -> dict:
    """COSTAUD H-AUD-SLIPT-S descriptive p99 per tier rebuilt from meas/full/stop + taker (crypto, slip finite)."""
    ref = json.loads((C.ROOT / "scratchpad" / "costaud" / "out" / "stats_results.json").read_text(encoding="utf-8"))["H-AUD-SLIPT-S"]["desc"]
    parts = []
    for f in sorted((C.MEAS / "stop").glob("*.parquet")):
        s = pl.read_parquet(f, columns=["i", "j", "slip"]).filter(pl.col("j") >= 0)
        t = pl.read_parquet(C.MEAS / "taker" / f.name, columns=["i", "tier", "cls"])
        parts.append(s.join(t, on="i", how="left").select("tier", "cls", "slip"))
    A = pl.concat(parts).filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    out = {}
    for code, name in ((0, "liquid"), (1, "mid"), (2, "illiquid")):
        g = A.filter(pl.col("tier") == code)
        p99 = float(g["slip"].quantile(0.99))
        out[name] = {"n": g.height, "p99": p99, "ref_n": ref[name]["n"], "ref_p99": ref[name]["p99"],
                     "match": bool(g.height == ref[name]["n"] and abs(p99 - ref[name]["p99"]) < 1e-9)}
    return {"tiers": out, "pass": all(v["match"] for v in out.values())}


def ws10_liquid() -> dict:
    """H-WS10-3's ms-tape liquid stop p99 per symbol (TEST days, s300) rebuilt from data/research/ws10/day."""
    from ai_trader.research import micro_ws10_fit as W

    st = W.read_kind("stop").with_columns(W.seg_col(pl.col("date")).alias("seg")).filter(pl.col("seg") == "TEST")
    ref = None
    for line in (C.ROOT / "research" / "hypotheses_results.jsonl").read_text(encoding="utf-8").splitlines():
        if '"id": "H-WS10-3"' in line:
            ref = json.loads(line)["metrics"]
            break
    out = {}
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"):
        x = st.filter(pl.col("symbol") == s)["s300"].to_numpy()
        p = float(np.quantile(x, 0.99)) if len(x) else float("nan")
        r = (ref or {}).get(s, {}).get("stop_p99")
        out[s] = {"n": int(len(x)), "p99": p, "recorded": r, "match": bool(r is not None and abs(p - r) < 1e-6)}
    return {"symbols": out, "max_p99": max(v["p99"] for v in out.values()), "pass": all(v["match"] for v in out.values()),
            "note": "H-WS10-3 is the source of COSTAUD's 2.8x (liquid 3 s p99 69.2 vs <= 25 bp on the tape)"}


# ---------------------------------------------------------------------------------------------- (c) counts and mechanics
def event_set(E: pl.DataFrame) -> dict:
    """MSTAPE's crypto events equal COSTAUD's triggered crypto stop rows with a mid / illiquid decision tier."""
    parts = []
    for f in sorted((C.MEAS / "stop").glob("*.parquet")):
        if f.stem in C.REFUSED:
            continue
        s = pl.read_parquet(f, columns=["i", "side", "k", "j", "slip"]).filter(pl.col("j") >= 0)
        t = pl.read_parquet(C.MEAS / "taker" / f.name, columns=["i", "tier", "cls"]).unique("i", keep="first")
        x = s.join(t, on="i", how="left").filter((pl.col("cls") == "crypto") & pl.col("tier").is_in([1, 2]))
        if x.height:
            parts.append(x.with_columns(pl.lit(f.stem).alias("symbol")))
    A = pl.concat(parts).with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
    M = E.filter(pl.col("cls") == "crypto").select("symbol", "i", "side", "k", "j", "tier")
    key = ["symbol", "i", "side", "k", "j"]
    only_a = A.join(M, on=key, how="anti").height
    only_m = M.join(A, on=key, how="anti").height
    return {"costaud_triggered_crypto": {C.TIER_NAME[t]: int((A["tier"] == t).sum()) for t in (1, 2)},
            "costaud_slip_finite": {C.TIER_NAME[t]: int(((A["tier"] == t) & A["slip"].is_not_nan()).sum()) for t in (1, 2)},
            "mstape_crypto": {C.TIER_NAME[t]: int((M["tier"] == t).sum()) for t in (1, 2)},
            "only_costaud": only_a, "only_mstape": only_m, "pass": only_a == 0 and only_m == 0}


def counts(cr: pl.DataFrame, tf: pl.DataFrame, exc: dict) -> dict:
    out = {"exclusions": exc}
    by = (cr.group_by("tier", "part", "k").agg(pl.len().alias("n"), pl.col("dayi").n_unique().alias("days"),
                                               pl.col("symbol").n_unique().alias("symbols")).sort("tier", "part", "k"))
    out["by_tier_part_k"] = by.to_dicts()
    tp = {}
    for t in (C.MID, C.ILL):
        for p in C.PARTS:
            g = cr.filter((pl.col("tier") == t) & (pl.col("part") == p))
            per_day = g.group_by("dayi").len()["len"].to_numpy() if g.height else np.array([0])
            tp[f"{C.TIER_NAME[t]}_{p}"] = {
                "n": g.height, "days": int(g["dayi"].n_unique()), "symbols": int(g["symbol"].n_unique()),
                "symbol_days": int(g.select("symbol", "dayi").unique().height),
                "trigger_seconds": int((g["t_trig"] // 1000).n_unique()), "per_day_min": int(per_day.min()),
                "per_day_median": float(np.median(per_day)), "per_day_max": int(per_day.max()),
                "max_day_share": float(per_day.max() / max(per_day.sum(), 1)),
                "first_day": C.iso(int(g["dayi"].min()) * C.DAY) if g.height else None,
                "last_day": C.iso(int(g["dayi"].max()) * C.DAY) if g.height else None}
    out["tier_part"] = tp
    # D-ST-2: presence (not values) of the fill inputs
    d2 = {}
    for t in (C.MID, C.ILL):
        g = cr.filter(pl.col("tier") == t)
        nanq = g.filter(~pl.col("px_q").is_finite())
        d2[C.TIER_NAME[t]] = {"px_q_nan": nanq.height, "px_q_nan_worst3000_finite": int(nanq["worst_3000"].is_finite().sum()),
                              "beyond_300_nan": int((~g["beyond_300"].is_finite()).sum()),
                              "beyond_0_nan": int((~g["beyond_0"].is_finite()).sum()),
                              "beyond_1000_nan": int((~g["beyond_1000"].is_finite()).sum())}
    out["D-ST-2"] = d2
    # TradFi sample (AUD-STOPB-TF): sessions of the trigger time
    from ai_trader.research.costaud.premise import session_of

    if tf.height:
        sess = session_of(tf["t_trig"].to_numpy())
        tfs = tf.with_columns(pl.Series("session", sess))
        out["tradfi"] = {
            "by_tier_session": tfs.group_by("tier", "session").agg(pl.len().alias("n"), pl.col("symbol").n_unique().alias("symbols"),
                                                                   pl.col("dayi").n_unique().alias("days")).sort("tier", "session").to_dicts(),
            "off_hours_by_tier_part": tfs.filter(pl.col("session") != "us_cash").group_by("tier", "part").agg(
                pl.len().alias("n"), pl.col("dayi").n_unique().alias("days"), pl.col("symbol").n_unique().alias("symbols")).sort("tier", "part").to_dicts(),
            "symbols": sorted(tf["symbol"].unique().to_list()), "stypes": tf.group_by("stype").len().to_dicts()}
    return out


def trigger_timing(cr: pl.DataFrame) -> dict:
    """mstape's trigger print vs its 3 s candle on 3 fixed symbol-days (the three largest mid symbol-days): dt_trig_ms quantiles."""
    g = cr.filter(pl.col("tier") == C.MID)
    sd = g.group_by("symbol", "dayi").len().sort(["len", "symbol", "dayi"], descending=[True, False, False]).head(3)
    out = []
    for s, d, n in sd.iter_rows():
        x = g.filter((pl.col("symbol") == s) & (pl.col("dayi") == d))["dt_trig_ms"].to_numpy().astype(float)
        out.append({"symbol": s, "day": C.iso(d * C.DAY), "n": int(n), "q01": float(np.quantile(x, 0.01)), "q50": float(np.median(x)),
                    "q99": float(np.quantile(x, 0.99)), "share_in_candle": float(((x >= 0) & (x < 3000)).mean())})
    allx = g["dt_trig_ms"].to_numpy().astype(float)
    return {"symbol_days": out, "all_mid_share_in_candle": float(((allx >= 0) & (allx < 3000)).mean()),
            "all_mid_share_late_one_candle": float(((allx >= 3000) & (allx < 6000)).mean()),
            "pass": all(0 <= r["q50"] < 3000 for r in out)}


def mark_coverage(cr: pl.DataFrame) -> dict:
    """Mark-bracket sample sizes: events on markk crypto coins, those whose 1m mark crosses the level in the trigger or the
    next minute, and c3 day coverage. Counts only (no slip)."""
    mks = set(D.markk_symbols())
    out = {"markk_symbols": sorted(mks)}
    ev = cr.filter(pl.col("symbol").is_in(sorted(mks)))
    for t in (C.MID, C.ILL):
        e = ev.filter(pl.col("tier") == t)
        parts = []
        for s in e["symbol"].unique().sort().to_list():
            mk = pl.read_parquet(C.MARKK / f"{s}.parquet", columns=["ts", "high", "low"]).sort("ts")
            x = e.filter(pl.col("symbol") == s)
            parts.append(x.select("part").with_columns(pl.Series("mark_m", D.mark_cross(x, mk)), pl.lit(s).alias("symbol")))
        m = pl.concat(parts) if parts else pl.DataFrame({"part": [], "mark_m": [], "symbol": []})
        out[C.TIER_NAME[t]] = {"coins": int(e["symbol"].n_unique()), "events": e.height,
                               "mark_cross_events": int((m["mark_m"] >= 0).sum()) if m.height else 0,
                               "by_part": {p: {"events": int((m["part"] == p).sum()), "cross": int(((m["part"] == p) & (m["mark_m"] >= 0)).sum())}
                                           for p in C.PARTS} if m.height else {},
                               "coins_list": sorted(e["symbol"].unique().to_list())}
    days = cr["dayi"].unique().to_list()
    from datetime import UTC, datetime

    have = [d for d in days if (C.C3 / f"{datetime.fromtimestamp(d * 86400, UTC):%Y-%m-%d}.parquet").exists()]
    out["c3_days_covered"] = f"{len(have)}/{len(days)}"
    return out


# ---------------------------------------------------------------------------------------------- (e) pilot SE (3 s statistic)
def pilot(cr: pl.DataFrame) -> dict:
    """Bootstrap SE of the 3 s p99 (COSTAUD's published statistic) on mstape's exact crypto event set, per tier and part;
    the registered MDE uses SE / 2.8 (the tape is about 2.8x tighter) x 2.49. No tape value is read."""
    P = D.paired_3s(cr.select("symbol", "i", "side", "k", "j", "tier", "part", "dayi"))
    out = {}
    for t in (C.MID, C.ILL):
        for p in C.PARTS:
            g = P.filter((pl.col("tier") == t) & (pl.col("part") == p) & pl.col("slip3").is_not_nan() & pl.col("slip3").is_not_null())
            x = g["slip3"].to_numpy()
            dr = C.boot(g["dayi"].to_numpy(), lambda idx: float(np.quantile(x[idx], C.P99)), reps=500)
            se = float(np.std(dr, ddof=1))
            out[f"{C.TIER_NAME[t]}_{p}"] = {"n_paired": int(len(x)), "days": int(g["dayi"].n_unique()), "se_3s_p99": se,
                                            "se_tape_scaled": se / C.CALIB, "mde_tape": 2.49 * se / C.CALIB}
    out["paired_with_3s_slip"] = {C.TIER_NAME[t]: int(((P["tier"] == t) & P["slip3"].is_not_nan() & P["slip3"].is_not_null()).sum()) for t in (1, 2)}
    return out


# ---------------------------------------------------------------------------------------------- (d) metric sanity
def sanity() -> dict:
    chk = {}
    # S: px_q NaN falls back to worst_3000; beyond_300 worse wins; all NaN -> NaN; side sign
    s = C.tape_slip(np.array([np.nan, 99.0, np.nan]), np.array([98.0, 97.0, np.nan]), np.array([1.0, 500.0, np.nan]),
                    np.array([100.0, 100.0, 100.0]), np.array([1, 1, 1]))
    chk["S_fallback"] = bool(abs(s[0] - 1e4 * np.log(100 / 98)) < 1e-9 and s[1] == 500.0 and np.isnan(s[2]))
    s2 = C.tape_slip(np.array([101.0]), np.array([np.nan]), np.array([-5.0]), np.array([100.0]), np.array([-1]))
    chk["S_short_sign"] = bool(abs(s2[0] - 1e4 * np.log(1.01)) < 1e-9)
    # rule: bounds on the grid edge, above the grid, missing part
    chk["rule_edges"] = (C.budget_from_bounds({"A": 25.0, "B": 24.0}) == 25.0 and C.budget_from_bounds({"A": 25.01, "B": 1.0}) == 35.0
                         and C.budget_from_bounds({"A": 61.0, "B": 1.0}) is None and C.budget_from_bounds({"A": None, "B": 1.0}) is None)
    r = C.apply_rule({"A": 20.0, "B": 30.0}, {"A": 36.0, "B": 10.0})
    chk["rule_step_up"] = r["budget_tape"] == 35.0 and r["budget"] == 45.0 and r["mark_step_up"]
    chk["rule_step_above"] = C.apply_rule({"A": 50.0, "B": 59.0}, {"A": 70.0})["budget"] is None
    # empty and single-day samples
    w = C.woodruff(np.array([]), np.array([]))
    chk["woodruff_empty"] = w["point"] is None
    chk["boot_empty"] = len(C.boot(np.array([]), lambda i: 0.0, reps=5)) == 0
    one = C.woodruff(np.arange(100.0), np.zeros(100))
    chk["woodruff_one_day"] = one["point"] is not None and one["hi"] >= one["point"]
    chk["p_floor"] = abs(C.p_gt_boot(np.full(2000, 50.0), 25.0) - 1 / 2001) < 1e-12
    a = C.analytic_q_p(np.r_[np.zeros(980), np.full(20, 100.0)], np.repeat(np.arange(10), 100), 25.0)
    chk["analytic_direction"] = a["p_gt"] is not None and a["p_gt"] < 0.5
    return {"checks": chk, "pass": all(bool(v) for v in chk.values())}


def run() -> dict:
    E = D.raw_events()
    cr, tf, exc = D.exclusions(E)
    res = {"comparators": comparators(), "costaud_3s": costaud_3s_p99(), "ws10_liquid": ws10_liquid(), "event_set": event_set(E),
           "counts": counts(cr, tf, exc), "trigger_timing": trigger_timing(cr), "mark_coverage": mark_coverage(cr),
           "pilot": pilot(cr), "sanity": sanity(),
           "weighting": "per event (each stop event weight 1; pooled quantile), as COSTAUD's H-AUD-SLIPT-S",
           "D-ST-3": "not run: no network access in this programme (the brief forbids downloads; HEAD requests skipped)"}
    res["all_pass"] = bool(res["comparators"]["config_ok"] and res["comparators"]["max_loss_ok"] and res["costaud_3s"]["pass"]
                           and res["event_set"]["pass"] and res["trigger_timing"]["pass"] and res["sanity"]["pass"])
    res["ws10_reproduced"] = res["ws10_liquid"]["pass"]
    C.save("premise.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable(r), indent=1)[:20000])
    sys.exit(0 if r["all_pass"] else 1)
