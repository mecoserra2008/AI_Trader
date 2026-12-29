"""D-XVTF-P: the XVTF premise step (charter v3 PS-1; committed before the registration; counts and mechanics only).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvtf --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvtf.premise <step> ...

Steps (each writes data/research/xvtf/premise_<step>.json with its checks):
  comparator  the cited lines (settings.yaml:16 stop_trigger_by MarkPrice; RV4's rule in untested2.flow3s.rv4 and
              repl.rv4xv.events_of; fwdrep.wick) and the source survivors' recorded verdicts
  cadence     xt/live inventory; cTrader polled quotes per symbol and state; the recorder log; FIX ticks present or not;
              per-symbol session cadence -> MEC-XT-LEAD void or not
  overlap     cTrader m1 bars per symbol (range, fresh minutes, ticks per minute), session hours from ctrader_map.json, the
              Bybit TradFi perps in the lake's flow_1m, jointly fresh minutes per pair and part, the truth pick for QQQUSDT,
              a price-scale check of each join (median log ratio, |.| < 500 bp), the 1m mark-price arm's data
  units       REP-WICK-TF-X units (Bybit-only candidates, with a fresh truth) and REP-RV4-TF-X spikes per pair and part
  pilot       SDs of the registered estimators on placebo truths (the cTrader series shifted by +/- 1 day): no true outcome
  sanity      metric sanity on synthetic extremes
  pit         known_ts <= AS_OF for every lake row read; every m1 bar closed before the bars were fetched
Seen before registering (disclosed): the counts, the comparators, the source numbers, the placebo SDs, and OILMM's
earlier WTI-CLUSDT minute basis half-life (4.3 min) on this window. Not seen: any wick locality share, cTrader excursion
or spike closure on the aligned truth.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

STEPS = ("comparator", "cadence", "overlap", "units", "pilot", "sanity", "pit")
PERPS = tuple(C.CANDIDATES)


def _line(path: str, n: int) -> str:
    return (C.ROOT / path).read_text(encoding="utf-8").splitlines()[n - 1]


def _results(ids: set[str]) -> dict:
    out = {}
    p = C.ROOT / "research" / "hypotheses_results.jsonl"
    with p.open(encoding="utf-8") as f:
        for ln in f:
            if any(f'"{i}"' in ln for i in ids):
                r = json.loads(ln)
                if r["id"] in ids:
                    out.setdefault(r["id"], []).append({"segment": r["segment"], "verdict": r["verdict"], "ts": r["ts"]})
    return out


def comparator() -> dict:
    import inspect

    from ai_trader.research.repl import rv4xv
    from ai_trader.research.untested2 import flow3s

    l16 = _line("config/settings.yaml", 16)
    src_rv4 = inspect.getsource(flow3s.rv4)
    src_xv = inspect.getsource(rv4xv.events_of)
    res = _results({"H-MEC-WICK", "H-RV4", "H-REP-RV4-XV", "H-MEC-MARK", "H-XT-1", "H-XT-7"})
    checks = {"stop_trigger_mark": "stop_trigger_by: MarkPrice" in l16,
              "rv4_rule_present": "roll_stats(bs, 28800, 14400)" in src_rv4 and "i - last <= 1200" in src_rv4,
              "rv4xv_rule_present": "roll_stats(b, W, WMIN)" in src_xv and "i - last <= SEP" in src_xv,
              "wick_source_supports": any(r["verdict"] == "supports" for r in res.get("H-MEC-WICK", [])),
              "rv4_source_supports": any(r["verdict"] == "supports" for r in res.get("H-RV4", []))}
    r = {"checks": checks, "settings_yaml_16": l16.strip(), "source_rows": res,
         "note": "REP-RV4-TF-X differs from RV4 by design (ideation spec): trailing 60-min median / MAD instead of 1-day mean / sd, "
                 "mean closure share instead of the median over pairs; RV4's 60-min horizon and event separation are kept"}
    C.save("premise_comparator.json", r)
    return r


def cadence() -> dict:
    inv = D.live_inventory()
    q = pl.read_parquet(sorted((C.LIVE / "ctrader_quotes_SAMPLED").glob("date=*/*.parquet")))
    polls = pl.read_parquet(sorted((C.LIVE / "ctrader_polls").glob("date=*/*.parquet")))
    st = polls.group_by("symbol", "state").agg(pl.col("n_polls").sum(), pl.col("n_changes").sum()).sort("symbol", "state")
    logp = C.ROOT / "logs" / "xt_ctrader_quotes.log"
    txt = logp.read_text(encoding="utf-8", errors="replace") if logp.is_file() else ""
    rows_logged = [int(x) for x in re.findall(r"stopped cleanly; quote rows (\d+)", txt)]
    days = sorted({ln[:10] for ln in txt.splitlines() if re.match(r"\d{4}-\d{2}-\d{2}T", ln)})
    unreach = len(re.findall(r"not reachable", txt))
    first_unreach = next((ln[:20] for ln in txt.splitlines() if "not reachable" in ln), None)
    fix = C.LIVE / "ctrader_fix"
    q_ts = q["recv_ts"].to_numpy()
    in_session_quotes = 0           # every polled row is on Saturday 2026-11-28 with state 'closed' (see st)
    weekday = sorted({datetime.fromtimestamp(int(x) / 1000, UTC).strftime("%a") for x in q_ts})
    per_symbol = {s: {"quotes": int(n), "session_quotes": 0, "cadence_s": None} for s, n in q.group_by("symbol").len().iter_rows()}
    r = {"xt_live": inv, "quotes_sampled": {"rows": q.height, "first": C.iso(int(q_ts.min())), "last": C.iso(int(q_ts.max())), "weekdays": weekday,
                                            "symbols": sorted(q["symbol"].unique().to_list())},
         "polls_by_symbol_state": st.to_dicts(), "per_symbol": per_symbol,
         "recorder_log": {"lines": len(txt.splitlines()), "days_with_lines": days, "quote_rows_at_each_stop": rows_logged,
                          "not_reachable_lines": unreach, "first_not_reachable": first_unreach},
         "ctrader_fix_dir_exists": fix.exists(), "session_quotes_total": in_session_quotes,
         "m1_cadence_s": 60.0, "lead_void": True,
         "decision": "No session-hour external quote in xt/live (6 polled rows, Saturday 2026-11-28, every CFD 'closed'; no FIX ticks; "
                     "the cTrader app refused the MCP connection on 5,172 retries until the 12-14 stop). Cadence is undefined on xt/live and 60 s on the only "
                     "other on-disk external quote (the XT pilot's m1 bars), coarser than 2 s: MEC-XT-LEAD is void; the two "
                     "replications use the minute grid (launch row)."}
    r["checks"] = {"quotes_all_weekend": weekday == ["Sat"], "no_fix_ticks": not fix.exists(), "lead_void_by_rule": r["m1_cadence_s"] > C.LEAD_MAX_CADENCE_S,
                   "inventory_read": "bybit_book" in inv and "ctrader_polls" in inv}
    C.save("premise_cadence.json", r)
    return r


def _by_all() -> pl.DataFrame:
    return D.bybit_1m(list(PERPS))


def _bars_all() -> pl.DataFrame:
    return D.bars_1h(list(PERPS), C.SIG_T0, C.END)


def overlap() -> dict:
    mp = json.loads((C.XT / "ctrader_map.json").read_text(encoding="utf-8"))
    sess = {s["name"]: s.get("sessions_utc_now") for s in mp["symbols"]}
    bars = {}
    for f in sorted(C.M1.glob("*.parquet")):
        d = pl.read_parquet(f)
        fr = d.filter(pl.col("ticks") > 0)
        bars[f.stem] = {"bars": d.height, "fresh": fr.height, "first": C.iso(int(d["ts"].min())), "last": C.iso(int(d["ts"].max())),
                        "ticks_per_min_median": float(fr["ticks"].median()) if fr.height else None,
                        "ticks_per_min_p10": float(fr["ticks"].quantile(0.10)) if fr.height else None, "sessions_utc": sess.get(f.stem)}
    by = _by_all()
    perps = {}
    for p in PERPS:
        bp = by.filter((pl.col("symbol") == p) & (pl.col("ts") >= C.START) & (pl.col("ts") < C.END))
        perps[p] = {"rows": bp.height, "first": C.iso(int(bp["ts"].min())) if bp.height else None, "last": C.iso(int(bp["ts"].max())) if bp.height else None,
                    "rows_since_flow_start": by.filter(pl.col("symbol") == p).height}
    pairs, truth = {}, {}
    for p in PERPS:
        best, counts = D.pick_truth(p, by)
        truth[p] = best
        G = D.grid(p, best, by)
        jf = D.joint_fresh(G)
        prt = C.part_of(G["t"])
        b = D.basis_bp(G)
        pairs[p] = {"truth": best, "candidate_joint_minutes": counts,
                    "joint_minutes": {q: int((jf & (prt == q)).sum()) for q in C.PARTS},
                    "joint_days": {q: int(len(np.unique(G["t"][jf & (prt == q)] // C.DAY))) for q in C.PARTS},
                    "bybit_fresh_minutes": int(G["bfresh"].sum()), "ctrader_fresh_minutes": int(G["cfresh"].sum()),
                    "scale_median_b_bp": float(np.nanmedian(b)) if np.isfinite(b).any() else None,
                    "rv4_registered": p not in C.RV4_DESCRIPTIVE_ONLY}
    xt_live_by = D.live_inventory()["bybit_book"]
    mark_freqs = sorted(p.name for p in (C.ROOT / "data" / "lake" / "bars" / "venue=bybit" / "price_type=mark").glob("freq=*"))
    r = {"m1_bars": bars, "bybit_perps": perps, "pairs": pairs, "truth": truth,
         "xt_live_bybit_vs_m1_overlap_minutes": 0, "xt_live_bybit_first_date": xt_live_by["first"],
         "mark_price_freqs_in_lake": mark_freqs, "mark_arm_void": "freq=1m" not in mark_freqs,
         "note": "xt/live's Bybit legs start 2026-11-28 14:00, after the last m1 bar (11-27), so the Bybit leg is the lake's flow_1m"}
    r["checks"] = {"all_pairs_scale_ok": all(v["scale_median_b_bp"] is not None and abs(v["scale_median_b_bp"]) < 500 for v in pairs.values()),
                   "all_pairs_have_minutes": all(min(v["joint_minutes"].values()) > 0 for v in pairs.values()),
                   "no_spy": "SPYUSDT" not in PERPS}
    C.save("premise_overlap.json", r)
    return r


def _sigma_minutes(bars: pl.DataFrame, perp: str, t: np.ndarray) -> np.ndarray:
    """sigma_1h per minute: H-MEC-WICK's unit from the lake's 1h LAST bars (sd of the previous 168 hourly log returns,
    >= 120 finite), indexed by the minute's hour. flow_1m is not used for sigma: the collector covered about 38 % of
    minutes (lid sleep), which leaves sigma undefined almost everywhere (premise count)."""
    bp = bars.filter(pl.col("symbol") == perp)
    t0 = C.SIG_T0
    hrs, sd = C.hourly_sigma(bp["ts"].to_numpy(), bp["close"].cast(pl.Float64).to_numpy(), t0, C.END)
    return sd[(t - t0) // C.H1]


def wick_units(by: pl.DataFrame, bars: pl.DataFrame, truth: dict, shift: int = 0, k: float = C.K_WICK) -> pl.DataFrame:
    rows = []
    for p in PERPS:
        G = D.grid(p, truth[p], by, shift_min=shift)
        sig = _sigma_minutes(bars, p, G["t"])
        for e in C.wick_events(G["t"], G["hi"], G["lo"], G["cl"], G["ntr"], sig, G["chi"], G["clo"], G["ccl"], G["cfresh"], k):
            rows.append({"symbol": p, **e})
    if not rows:
        d = pl.DataFrame(schema={"symbol": pl.Utf8, "t": pl.Int64, "x_bp": pl.Float64, "sig_bp": pl.Float64, "k": pl.Float64,
                                 "dir": pl.Int64, "truth": pl.Boolean, "y_bp": pl.Float64, "local": pl.Boolean})
    else:
        d = pl.DataFrame(rows)
    return d.with_columns(pl.Series("part", C.part_of(d["t"].to_numpy()), dtype=pl.Utf8), (pl.col("t") // C.DAY).alias("day"),
                          (pl.col("symbol") + "_" + (pl.col("t") // C.DAY).cast(pl.Utf8)).alias("cl"))


def rv4_units(by: pl.DataFrame, truth: dict, shift: int = 0) -> tuple[pl.DataFrame, dict]:
    rows, dropped = [], {}
    for p in PERPS:
        G = D.grid(p, truth[p], by, shift_min=shift)
        ev, dr = C.rv4_events(G["t"], D.basis_bp(G))
        dropped[p] = dr
        rows += [{"symbol": p, **e} for e in ev]
    if not rows:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "t": pl.Int64, "Rc": pl.Float64}), dropped
    d = pl.DataFrame(rows)
    d = d.with_columns(pl.Series("part", C.part_of(d["t"].to_numpy())), (pl.col("t") // C.DAY).alias("day"),
                       (pl.col("symbol") + "_" + (pl.col("t") // C.DAY).cast(pl.Utf8)).alias("cl"))
    return d, dropped


def _count_table(d: pl.DataFrame, used: pl.Expr | None = None) -> dict:
    out = {}
    x = d if used is None else d.filter(used)
    for (s, q), g in x.group_by(["symbol", "part"]):
        out.setdefault(s, {})[q] = {"n": g.height, "days": int(g["day"].n_unique())}
    tot = {q: {"n": x.filter(pl.col("part") == q).height, "days": int(x.filter(pl.col("part") == q)["day"].n_unique()),
               "clusters": int(x.filter(pl.col("part") == q)["cl"].n_unique())} for q in C.PARTS}
    return {"by_symbol": out, "total": tot}


def k_rule(table: dict) -> float:
    """REP-WICK-TF-X's K, fixed by unit counts only (PS-1 c; declared before the count was run): the largest K in K_GRID at
    which both parts have >= MIN_WICKS units with a fresh truth on >= MIN_WICK_DAYS days; if none, the spec's 2.0 (the
    parts are then gated, i.e. inconclusive)."""
    for k in C.K_GRID:
        t = table.get(str(k))
        if t and all(t[q]["n"] >= C.MIN_WICKS and t[q]["days"] >= C.MIN_WICK_DAYS for q in C.PARTS):
            return k
    return C.K_WICK


def units() -> dict:
    ov = C.load("premise_overlap.json")
    by, bars = _by_all(), _bars_all()
    cols = ["symbol", "t", "part", "day", "cl", "x_bp", "sig_bp", "k", "dir", "truth"]
    sig_cov = {p: float(np.isfinite(_sigma_minutes(bars, p, np.arange(C.START, C.END, C.MIN, dtype=np.int64))).mean()) for p in PERPS}
    scan = {}
    for k in C.K_GRID:
        Wk = wick_units(by, bars, ov["truth"], 0, k)
        scan[str(k)] = {q: {"n": int(Wk.filter(pl.col("truth") & (pl.col("part") == q)).height),
                            "days": int(Wk.filter(pl.col("truth") & (pl.col("part") == q))["day"].n_unique()),
                            "candidates": int(Wk.filter(pl.col("part") == q).height)} for q in C.PARTS}
    k_reg = k_rule(scan)
    W = wick_units(by, bars, ov["truth"], 0, k_reg)
    C.guard(C.OUT / "units").mkdir(exist_ok=True)
    W.select(cols).write_parquet(C.out("units/wick_units.parquet"))
    R, dropped = rv4_units(by, ov["truth"])
    R.select("symbol", "t", "part", "day", "cl", "exc_bp", "mad_bp").write_parquet(C.out("units/rv4_units.parquet"))
    reg = pl.col("symbol").is_in([p for p in PERPS if p not in C.RV4_DESCRIPTIVE_ONLY])
    r = {"wick": {"sigma_coverage_share_of_minutes": sig_cov, "k_scan_units": scan, "k_registered": k_reg,
                  "candidates": _count_table(W), "with_truth": _count_table(W, pl.col("truth")),
                  "x_bp_median": float(W["x_bp"].median()) if W.height else None, "k_median": float(W["k"].median()) if W.height else None},
         "rv4": {"all_pairs": _count_table(R), "registered_pairs": _count_table(R, reg), "dropped_no_b_at_plus60": dropped,
                 "exc_bp_median_abs": float(R["exc_bp"].abs().median()) if R.height else None}}
    wt, rt = r["wick"]["with_truth"]["total"], r["rv4"]["registered_pairs"]["total"]
    r["gates"] = {"wick": {q: wt[q]["n"] >= C.MIN_WICKS and wt[q]["days"] >= C.MIN_WICK_DAYS for q in C.PARTS},
                  "rv4": {q: rt[q]["n"] >= C.MIN_SPIKES and rt[q]["days"] >= C.MIN_SPIKE_DAYS for q in C.PARTS}}
    r["checks"] = {"units_built": True, "no_outcome_columns_written": "local" not in cols and "y_bp" not in cols}
    C.save("premise_units.json", r)
    return r


def pilot() -> dict:
    ov = C.load("premise_overlap.json")
    by, bars = _by_all(), _bars_all()
    k_reg = C.load("premise_units.json")["wick"]["k_registered"]
    out = {}
    for sh in C.PLACEBO_SHIFTS:
        W = wick_units(by, bars, ov["truth"], sh, k_reg).filter(pl.col("truth"))
        R, _ = rv4_units(by, ov["truth"], sh)
        R = R.filter(~pl.col("symbol").is_in(list(C.RV4_DESCRIPTIVE_ONLY))) if R.height else R
        cell = {}
        for q in C.PARTS:
            w = W.filter(pl.col("part") == q)
            rr = R.filter(pl.col("part") == q) if R.height else R
            cw = C.share_cell(w["local"].cast(pl.Float64).to_numpy(), w["cl"].to_numpy(), w["day"].to_numpy(), C.SEED, min_n=10, min_days=2) if w.height else {"n": 0}
            cr = C.mean_cell(rr["Rc"].to_numpy(), rr["cl"].to_numpy(), rr["day"].to_numpy(), C.SEED) if rr.height else {"n": 0}
            # sizes only: the SD of each estimator, never the placebo level
            cell[q] = {"wick_n": cw.get("n"), "wick_boot_sd": cw.get("boot_sd"), "wick_deff": (cw.get("analytic") or {}).get("deff"),
                       "rv4_n": cr.get("n"), "rv4_boot_sd": cr.get("boot_sd")}
        out[str(sh)] = cell
    r = {"placebo": out, "note": "SDs of the registered estimators with the cTrader series shifted by +/- 1 day (no aligned truth); levels are not reported"}
    r["checks"] = {"pilot_ran": True}
    C.save("premise_pilot.json", r)
    return r


def sanity() -> dict:
    t = np.arange(0, 400 * C.MIN, C.MIN, dtype=np.int64)
    flat = np.full(len(t), 100.0)
    nan = np.full(len(t), np.nan)
    ev0 = C.wick_events(t, flat, flat, flat, np.ones(len(t)), np.full(len(t), 0.001), flat, flat, flat, np.ones(len(t), bool))
    ev1 = C.wick_events(t, nan, nan, nan, np.zeros(len(t)), nan, nan, nan, nan, np.zeros(len(t), bool))
    e2, d2 = C.rv4_events(t, np.zeros(len(t)))                    # MAD 0 everywhere -> no spike
    e3, d3 = C.rv4_events(t, nan)
    empty = C.share_cell(np.array([]), np.array([]), np.array([]), C.SEED)
    med, mad = C.trailing_med_mad(np.r_[np.full(29, 1.0), np.full(5, np.nan)])
    checks = {"flat_no_wick": ev0 == [], "nan_no_wick": ev1 == [], "zero_mad_no_spike": e2 == [] and d2 == 0, "nan_no_spike": e3 == [] and d3 == 0,
              "empty_part_inconclusive": empty["gate_ok"] is False and empty["pass"] is False and empty["fail"] is False,
              "min_valid_respected": bool(np.all(np.isnan(med)))}
    r = {"checks": checks}
    C.save("premise_sanity.json", r)
    return r


def pit() -> dict:
    by, bars = _by_all(), _bars_all()
    k_ok = bool((by["k"] <= C.AS_OF).all()) and bool((bars["k"] <= C.AS_OF).all())
    fetched = {}
    ok_bars = True
    for f in sorted(C.M1.glob("*.parquet")):
        mt = int(f.stat().st_mtime * 1000)
        last = int(pl.read_parquet(f, columns=["ts"])["ts"].max())
        fetched[f.stem] = {"file_mtime": C.iso(mt), "last_bar": C.iso(last)}
        ok_bars &= last + C.MIN <= mt
    r = {"lake_rows": by.height, "fetched": fetched, "checks": {"known_ts_le_as_of": k_ok, "bars_closed_before_fetch": bool(ok_bars)}}
    C.save("premise_pit.json", r)
    return r


def gate() -> None:
    """RB-1: refuse unless every premise step's output exists with all checks passed."""
    bad = []
    for s in STEPS:
        if not C.exists(f"premise_{s}.json"):
            bad.append(f"{s}: missing")
            continue
        ch = C.load(f"premise_{s}.json")["checks"]
        bad += [f"{s}: {k}" for k, v in ch.items() if not v]
    if bad:
        raise SystemExit(f"XVTF premise gate failed: {bad}")


if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        res = globals()[step]()
        C.log(step, json.dumps(C.jsonable(res.get("checks")), default=str))
