"""D-LIQMAP-P, the premise step (charter v3 PS-1), run BEFORE registration: the comparator (file:line and a replay of the
live geometry.liq_map against the printed bins), reproductions (H-REP-LQ4F; LIQGATE's coverage and dedupe counts), coverage,
units, point-in-time checks and metric sanity. Counts and mechanics only: no realised liquidation USD is summed over any
target's event, hour or bar (the outcome joins cal.attach_realised, decay.attach_y and oidrop.attach_forced are not called).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name liqmap_<part> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqmap.premise <part>

Parts: comparator, repro_lq4f, repro_liqgate, coverage, units, pit, sanity. Each writes data/research/liqmap/premise_<part>.json
with `checks` and `all_pass`; run.py refuses to start until all pass (RB-1).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy.stats import norm

from . import cal, decay, oidrop
from . import common as C
from . import data as D

PARTS = ("comparator", "repro_lq4f", "repro_liqgate", "coverage", "units", "pit", "sanity")
ORIGIN = "aff21eb"          # origin/main when LIQMAP started; the archive (to AS_OF) was printed by this desk code
CURRENT = "origin/main"     # f64fa1c (DESKFIX, DCHK-9 items) later changed tape.py coverage and the card's LQ3 age line


def _save(part: str, res: dict) -> dict:
    res["all_pass"] = bool(all(res["checks"].values()))
    res["computed_at"] = datetime.now(UTC).isoformat()
    C.save(f"premise_{part}.json", res)
    C.log(part, json.dumps(C.jsonable(res["checks"])))
    return res


def gate() -> None:
    """RB-1: every premise part exists and passed."""
    bad = []
    for p in PARTS:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            bad.append(p)
    if bad:
        raise SystemExit(f"RB-1: premise parts missing or failed: {bad}")


def _origin_text(path: str, rev: str = ORIGIN) -> str:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def _lines(text: str, needles: dict[str, str]) -> dict:
    src = text.splitlines()
    out = {}
    for k, nd in needles.items():
        out[k] = next((i for i, s in enumerate(src, 1) if nd in s), None)
    return out


# ============================================================================ (a) comparator
CITES = {
    "src/ai_trader/desk/geometry.py": {"docstring liq_map assumptions": "liq_map       ESTIMATED liquidation clusters",
                                       "OI decreases not attributed (docstring)": "OI decreases are not attributed",
                                       "LIQ_LEVERAGE": "LIQ_LEVERAGE = (10.0, 25.0, 50.0)", "LIQ_MMR": "LIQ_MMR = 0.005",
                                       "LIQ_BIN_FRAC": "LIQ_BIN_FRAC = 0.0025", "def liq_map": "def liq_map(",
                                       "closed 1h bars, 7 d": "b = closed(bars1h, as_of).filter",
                                       "OI decrease skipped": "if a is None or z is None or z <= a:",
                                       "usd = dOI x typical price": "usd = (z - a) * tp[i]",
                                       "relative bin index": "k = math.floor(math.log(pl_ / price) / step)",
                                       "top-3 est_usd": "rows = sorted(d.items(), key=lambda kv: -kv[1])[:top]",
                                       "call in token_geometry": 'out["liq_map"] = liq_map(bars["1h"], oi, as_of, price)'},
    "src/ai_trader/desk/snapshot.py": {"OI REST 1h x 200": 'by.open_interest(s, "1h", 200)', "geometry.md liq line": "liq_map"},
    "src/ai_trader/desk/challenge.py": {"lq_card": "def lq_card(", "lq_card drops swept bins": "since = b1.filter(pl.col(\"event_ts\") >= t_map)",
                                        "lq_map newest site": "def lq_map(self, as_of: datetime)", "oi_model_7d": 'card["positioning"]["oi_model_7d"] = liq_map('},
    "src/ai_trader/desk/tape.py": {"liq_summary": "def liq_summary(", "q99 zero-filled": "thr = float(np.quantile(vals, 0.99))",
                                   "cluster_60m": 'out["cluster_60m"] = {"fired": bool(hits)'},
    "crates/at-flow/src/collector.rs": {"side Buy -> long": '"Buy" => "long"', "known_ts": "known_ts: received_ts.max(ts)"},
}


def comparator() -> dict:
    from ai_trader.desk.geometry import liq_map

    cites, shas, live_same, cur = {}, {}, {}, {}
    for path, nd in CITES.items():
        t = _origin_text(path)
        cites[path] = _lines(t, nd)
        tc = _origin_text(path, CURRENT)
        cur[path] = {"same_as_pin": tc == t, "lines_at_current": _lines(tc, nd)}
        shas[path] = hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]
        try:
            wt = (C.ROOT / path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            live_same[path] = wt == t
        except OSError:
            live_same[path] = None
    # replay of the LIVE function on every replayable printed (symbol, snapshot) before AS_OF
    mp, tk = D.maps(), D.tokens().filter(pl.col("snap") < C.AS_OF - C.H1)
    btc = cal.btc_source()
    n = exact = 0
    worst = 0.0
    snaps_ok: set[int] = set()
    by_src = {"btc_lake": [0, 0], "lq2_cache": [0, 0]}
    bad = []
    for r in tk.iter_rows(named=True):
        src = cal.source_for(r["symbol"], r["snap"], btc)
        if src is None:
            continue
        b, o = cal.frames_from_source(src)
        a = datetime.fromtimestamp(r["snap"] / 1000, UTC)
        lm = liq_map(b, o, a, r["price"])
        pr = mp.filter((pl.col("symbol") == r["symbol"]) & (pl.col("snap") == r["snap"]))
        pb = sorted(zip(pr["side"].to_list(), pr["center"].to_list(), pr["est"].to_list(), strict=True))
        rb = sorted([("long", x["price"], x["est_usd"]) for x in lm.get("long_liq_below", [])] +
                    [("short", x["price"], x["est_usd"]) for x in lm.get("short_liq_above", [])])
        same = len(pb) == len(rb) and all(abs(p[1] - q[1]) <= 1e-6 * p[1] for p, q in zip(pb, rb, strict=True))
        rel = max((abs(p[2] - q[2]) / max(p[2], 1.0) for p, q in zip(pb, rb, strict=True)), default=0.0) if same else None
        ok = bool(same and rel is not None and rel <= 1e-3)
        k = "btc_lake" if r["symbol"] == "BTCUSDT" else "lq2_cache"
        by_src[k][0] += 1
        by_src[k][1] += ok
        n += 1
        exact += ok
        if ok:
            worst = max(worst, rel)
            snaps_ok.add(r["snap"])
        elif len(bad) < 5:
            bad.append({"symbol": r["symbol"], "snap": C.iso(r["snap"]), "printed": pb[:2], "replay": rb[:2]})
    # the LQ2 cache OI convention (BTC, against the lake's 1h OI)
    cb = D.lq2_cache("BTCUSDT")
    lk = D.oi("1h", ["BTCUSDT"], start_ms=C.ms(2026, 10, 1)).select(pl.col("t").alias("ts"), pl.col("oi").alias("oi_l"))
    j = cb.with_columns((pl.col("ts") + C.H1).alias("ts")).join(lk, on="ts")
    q = (j["oi"] / j["oi_l"]).to_numpy()
    res = {"pin": ORIGIN, "cites_origin": cites, "sha256_16_origin": shas, "working_tree_equals_pin": live_same, "current_origin": cur,
           "replay": {"pairs": n, "exact": exact, "share": exact / n if n else None, "snapshots_exact": len(snaps_ok),
                      "worst_rel_est": worst, "by_source": by_src, "mismatch_examples": bad},
           "lq2_cache_oi_convention": {"hours": int(len(q)), "ratio_cache_t_over_lake_t_plus_1h": float(np.median(q)), "sd": float(np.std(q))},
           "map_model": "geometry.liq_map: each closed 1h bar's OI increase (oi[t + 1 h] - oi[t]) x typical price, 50 / 50 sides, "
                        "10 / 25 / 50x equal weights, mmr 0.5 %, 0.25 % bins relative to the snapshot price, positions removed once "
                        "their liquidation price was traded through, OI decreases skipped, top 3 per side"}
    res["checks"] = {"cites_found": all(v is not None for d in cites.values() for v in d.values()),
                     "replay_ge_3_snapshots_exact": len(snaps_ok) >= 3, "replay_share_ge_0_99": bool(n and exact / n >= 0.99),
                     "cache_convention_half": bool(abs(float(np.median(q)) - 0.5) < 0.01)}
    return _save("comparator", res)


# ============================================================================ (b) reproductions
def repro_lq4f() -> dict:
    """H-REP-LQ4F (READAUD, 276 matched events, mean d +0.789, halves +0.67 / +0.86) with its frozen code; the lq4f.json
    write is redirected to data/research/liqmap/. Plus the same with the prints deduplicated (descriptive)."""
    from ai_trader.research.readaud import lq4f

    saved = {}
    orig_save = lq4f.C.save
    lq4f.C.save = lambda name, obj: saved.__setitem__(name, obj) or C.save(f"repro_{name}", obj)
    try:
        r = lq4f.study(B=4000)
    finally:
        lq4f.C.save = orig_save
    pub = {"matched": 276, "mean": 0.789, "first": 0.67, "second": 0.86}
    res = {"published": pub, "reproduced": {"matched": r["matched"], "mean": r["mean"], "ci95": r["ci95"],
                                             "first": r["halves"]["first"]["mean"], "second": r["halves"]["second"]["mean"],
                                             "usd_ratio": r["usd_ratio_event_over_placebo"], "days": r["days"]},
           "note": "REP-LQ4F summed raw lake rows (no dedupe); LIQMAP dedupes (DCHK9 / LIQGATE)."}
    res["checks"] = {"matched_276": r["matched"] == 276, "mean_0_789": abs(r["mean"] - 0.789) < 0.0006,
                     "halves": abs(r["halves"]["first"]["mean"] - 0.67) < 0.006 and abs(r["halves"]["second"]["mean"] - 0.86) < 0.006}
    return _save("repro_lq4f", res)


def repro_liqgate() -> dict:
    """LIQGATE's premise counts (liqgate_premise_2026-12-29.md (c)): 1,224 hours, 335 with no print (250 / 85), 483,834
    distinct prints from 631,508 raw rows (637,939 in all), covered-minute shares 49.5 % / 86.3 %, 33 alive no-print hours."""
    liq = D.liq_prints()
    raw = D.raw_liq_rows()
    hrs = D.covered_hours(liq)
    alive = D.alive_minutes_any()
    out = {}
    for p, (lo, hi) in C.MONTH_PARTS.items():
        H = np.arange(lo, hi, C.H1)
        hp = np.isin(H, hrs)
        am = alive[(alive * C.MIN >= lo) & (alive * C.MIN < hi)]
        ah = np.unique((am * C.MIN) // C.H1 * C.H1)
        covm = am[np.isin((am * C.MIN) // C.H1 * C.H1, hrs)]
        out[p] = {"hours": int(len(H)), "hours_no_print": int((~hp).sum()), "alive_no_print": int((~np.isin(ah, hrs)).sum()),
                  "covered_minutes_any_symbol": int(len(covm)), "share_minutes_covered": len(covm) / ((hi - lo) / C.MIN),
                  "prints": int(((liq["ts"] >= lo) & (liq["ts"] < hi)).sum())}
    res = {"per_part": out, "prints_dedup": liq.height, **raw, "hours_total": out["A"]["hours"] + out["B"]["hours"],
           "hours_no_print": out["A"]["hours_no_print"] + out["B"]["hours_no_print"],
           "published": {"hours": 1224, "no_print": 335, "no_print_A": 250, "no_print_B": 85, "dedup": 483834, "raw_window": 631508,
                         "raw_all": 637939, "covered_share_A": 0.4953, "covered_share_B": 0.8629, "alive_no_print": 33}}
    res["checks"] = {"hours_1224": res["hours_total"] == 1224, "no_print_335": res["hours_no_print"] == 335,
                     "no_print_250_85": out["A"]["hours_no_print"] == 250 and out["B"]["hours_no_print"] == 85,
                     "dedup_483834": liq.height == 483834, "raw_window_631508": raw["rows_in_window"] == 631508,
                     "covered_shares": abs(out["A"]["share_minutes_covered"] - 0.4953) < 0.001 and abs(out["B"]["share_minutes_covered"] - 0.8629) < 0.001,
                     "alive_no_print_33": out["A"]["alive_no_print"] + out["B"]["alive_no_print"] == 33}
    return _save("repro_liqgate", res)


# ============================================================================ (c) coverage
def coverage() -> dict:
    """Coverage of the printed universe: printed symbols with flow_1m (others have no path and no coverage: excluded),
    covered share of the 75-min event windows per snapshot split, and collector downtime (BTC flow rows) for context."""
    tk = D.tokens().filter(pl.col("snap") < C.AS_OF - C.H1)
    fs = set(D.flow_symbols())
    psyms = set(tk["symbol"].unique().to_list())
    hrs = D.covered_hours()
    bt = D.flow_minutes("BTCUSDT")["minute"].to_numpy().astype(np.int64)
    m0, m1 = C.LIQ_START // C.MIN, C.AS_OF // C.MIN
    down = 1.0 - len(bt[(bt >= m0) & (bt < m1)]) / (m1 - m0)
    # share of token-snapshots (with flow) whose 75 minutes after the snapshot are all covered
    shares = {}
    for p, (lo, hi) in C.SNAP_PARTS.items():
        x = tk.filter((pl.col("snap") >= lo) & (pl.col("snap") < hi) & pl.col("symbol").is_in(list(fs)))
        cov = []
        for sym, g in x.group_by("symbol"):
            cm = set(D.covered_minutes(D.flow_minutes(sym[0]), hrs).tolist())
            for s in g["snap"].to_list():
                a = s // C.MIN + 1
                cov.append(all((a + j) in cm for j in range(75)))
        shares[p] = {"token_snapshots": x.height, "share_window_covered": float(np.mean(cov)) if cov else None}
    days = {p: sorted({C.iso(s)[:10] for s in tk.filter((pl.col("snap") >= lo) & (pl.col("snap") < hi))["snap"].to_list()})
            for p, (lo, hi) in C.SNAP_PARTS.items()}
    res = {"printed_symbols": len(psyms), "printed_with_flow": len(psyms & fs), "printed_without_flow": sorted(psyms - fs),
           "token_snapshots": tk.height, "token_snapshots_with_flow": int(tk.filter(pl.col("symbol").is_in(list(fs))).height),
           "snapshot_days": {p: len(v) for p, v in days.items()}, "snapshot_day_list": days, "snapshots_per_part": {
               p: int(tk.filter((pl.col("snap") >= lo) & (pl.col("snap") < hi))["snap"].n_unique()) for p, (lo, hi) in C.SNAP_PARTS.items()},
           "november_snapshots": int(tk.filter(pl.col("snap") < C.ms(2026, 12, 1))["snap"].n_unique()),
           "window_coverage": shares, "btc_flow_downtime_share_11_08_to_as_of": down,
           "rule": "covered(sym, minute) iff a flow_1m row for the symbol in the minute AND >= 1 print on any symbol in its UTC hour (LIQGATE)"}
    res["checks"] = {"printed_with_flow_ge_30": len(psyms & fs) >= 30, "both_parts_ge_8_days": all(len(v) >= 8 for v in days.values())}
    return _save("coverage", res)


# ============================================================================ (d) units (no outcomes)
def _mde_median(sd: float, n: int, de: float) -> float | None:
    if n <= 0:
        return None
    return 2.49 * 1.2533 * sd * math.sqrt(de / n)


def units() -> dict:
    ev = cal.build_events(force=True)
    el = ev.filter(pl.col("covered") & (pl.col("part") != ""))
    out: dict = {"cal": {}, "net": {}, "decay": {}, "oidrop": {}}
    for p in ("A", "B"):
        x = el.filter(pl.col("part") == p)
        xe = -np.log1p(x["est"].to_numpy() / 1000.0)        # the log ratio if nothing were liquidated (est only, no outcome)
        sd = float(np.std(xe)) if len(xe) > 1 else float("nan")
        out["cal"][p] = {"events": x.height, "days": x["day"].n_unique(), "symbols": x["symbol"].n_unique(),
                         "by_side": dict(zip(*x.group_by("side").len().sort("side").to_dict(as_series=False).values(), strict=True)) if x.height else {},
                         "by_dist": dict(zip(*x.with_columns(pl.col("dist_pct").map_elements(cal.dist_bucket, return_dtype=pl.Utf8).alias("b"))
                                             .group_by("b").len().sort("b").to_dict(as_series=False).values(), strict=True)) if x.height else {},
                         "median_est_usd": float(x["est"].median()) if x.height else None,
                         "median_lag_min": float(x["lag_min"].median()) if x.height else None,
                         "sd_ln1p_est": sd, "mde_median_log_de3": _mde_median(sd, x.height, 3.0), "mde_median_log_de8": _mde_median(sd, x.height, 8.0),
                         "distance_to_threshold_if_zero_realised": float(np.median(xe) - C.CAL_THR) if len(xe) else None}
    out["cal"]["candidates_all"] = ev.height
    out["cal"]["dropped_uncovered"] = int(ev.filter(~pl.col("covered")).height)
    # NET: replayable events (est only)
    ne = cal.net_estimates(el)
    out["net"]["replayable_events"] = ne.height
    out["net"]["replay_match"] = int(ne["replay_match"].sum()) if ne.height else 0
    if ne.height:
        ne = ne.filter(pl.col("replay_match"))
        out["net"]["by_part"] = {p: {"events": ne.filter(pl.col("part") == p).height, "days": ne.filter(pl.col("part") == p)["day"].n_unique(),
                                     "symbols": ne.filter(pl.col("part") == p)["symbol"].n_unique()} for p in ("A", "B")}
        out["net"]["day_list"] = sorted({C.iso(d * C.DAY)[:10] for d in ne["day"].to_list()})
        r = (ne["est_net"].fill_null(0.0) / ne["est_gross_replay"]).to_numpy()
        out["net"]["net_over_gross_median"] = float(np.median(r))
        out["net"]["by_symbol"] = dict(zip(*ne.group_by("symbol").len().sort("len", descending=True).head(10).to_dict(as_series=False).values(), strict=True))
    # DECAY: eligible hours and event hours per map x bucket (no Y)
    dh = decay.build_hours(force=True)
    for p, name in decay.PARTS.items():
        x = dh.filter(pl.col("map") == name)
        out["decay"][p] = {"map": name, "symbols": x["symbol"].n_unique(),
                           "hours": {b: x.filter(pl.col("bucket") == b).height for b in ("young", "mid", "old")},
                           "event_hours": {b: int(x.filter((pl.col("bucket") == b) & pl.col("event")).height) for b in ("young", "mid", "old")},
                           "event_days": {b: x.filter((pl.col("bucket") == b) & pl.col("event"))["day"].n_unique() for b in ("young", "mid", "old")}}
        ny, no = out["decay"][p]["event_hours"]["young"], out["decay"][p]["event_hours"]["old"]
        # LQ4F: SE 0.092 at 276 events -> per-event sd x sqrt(DE) about 1.53
        se = math.sqrt(1.53 ** 2 / max(no, 1) + 0.25 * 1.53 ** 2 / max(ny, 1))
        out["decay"][p]["se_T_lq4f_scale"] = se
        out["decay"][p]["mde_T"] = 2.49 * se
        out["decay"][p]["power_at_full_decay"] = float(norm.cdf(0.5 * 0.79 / se - 1.6449))
    out["decay"]["map_as_of"] = decay.map_as_of_iso()
    # OIDROP: covered OI-decrease bars per month
    ob = oidrop.build_bars(force=True)
    u = oidrop.units(ob)
    for p in ("A", "B"):
        x = u.filter(pl.col("part") == p)
        allb = ob.filter((pl.col("part") == p) & (pl.col("oi1") < pl.col("oi0")))
        out["oidrop"][p] = {"bars": x.height, "days": x["day"].n_unique(), "symbols": x["symbol"].n_unique(),
                            "decrease_bars_any_coverage": allb.height, "share_fully_covered": x.height / max(allb.height, 1),
                            "mde_median_share_sd0_15_de3": _mde_median(0.15, x.height, 3.0)}
    out["oidrop"]["lake_oi4h_symbols_with_flow"] = ob["symbol"].n_unique()
    res = {"units": out, "weighting": {
        "CAL": "one event = one unit; median of the log ratio; UTC-day clusters (touch day)",
        "NET": "one replayable event = one unit; mean paired gain; UTC-day clusters",
        "DECAY": "one matched event = one unit; bucket means of d; UTC-day clusters, bootstrap stratified by bucket",
        "OIDROP": "one covered OI-decrease 4h bar = one unit; median share; UTC-day clusters (bar open day)"}}
    res["checks"] = {"cal_ge_30_per_part": all(out["cal"][p]["events"] >= 30 for p in ("A", "B")),
                     "oidrop_ge_30_per_part": all(out["oidrop"][p]["bars"] >= 30 for p in ("A", "B")),
                     "net_replay_all_match": bool(out["net"].get("replayable_events", 0) == out["net"].get("replay_match", -1))}
    return _save("units", res)


# ============================================================================ (e) point in time
def pit() -> dict:
    liq = D.liq_prints()
    fl = pl.scan_parquet(C.OUT / D.FLOW).select(pl.col("minute").max()).collect().item()
    ev = pl.read_parquet(C.OUT / cal.EVENTS)
    tk = D.tokens()
    dirs = {}
    for s in D.snapshot_dirs():
        t = datetime.strptime(f"{s.parent.name} {s.name}", "%Y-%m-%d %H%M").replace(tzinfo=UTC)
        dirs[f"{s.parent.name}/{s.name}"] = int(t.timestamp() * 1000)
    off = [(r["snap"] - dirs[r["dir"]]) / C.MIN for r in tk.unique("snap").iter_rows(named=True) if r["dir"] in dirs]
    o4 = D.oi("4h", start_ms=C.LIQ_START)
    res = {"liq_known_max": C.iso(int(liq["k"].max())), "liq_known_lt_event": int((liq["k"] < liq["ts"]).sum()),
           "flow_last_minute": C.iso(int(fl) * C.MIN), "touch_after_snapshot_min": int(ev["lag_min"].min()) if ev.height else None,
           "snapshot_as_of_minus_dir_minutes": [float(min(off)), float(max(off))], "oi4h_known_max": C.iso(int(o4["k"].max())),
           "events_after_as_of": int((ev["touch"] * C.MIN + C.REAL_WIN_MIN * C.MIN > C.AS_OF).sum()) if ev.height else 0}
    res["checks"] = {"liq_known_le_as_of": int(liq["k"].max()) <= C.AS_OF, "liq_known_ge_event": res["liq_known_lt_event"] == 0,
                     "flow_before_as_of": int(fl) * C.MIN < C.AS_OF, "touch_strictly_after": (res["touch_after_snapshot_min"] or 1) >= 1,
                     "snapshot_first_seen": -1 <= min(off) and max(off) <= 10, "oi_known_le_as_of": int(o4["k"].max()) <= C.AS_OF,
                     "windows_inside_as_of": res["events_after_as_of"] == 0}
    return _save("pit", res)


# ============================================================================ (f) metric sanity
def sanity() -> dict:
    ck = {}
    r = cal.cal_stats(np.array([]), np.array([]), np.array([]), np.array([]))
    ck["cal_empty"] = r["median"] is None and not r["pass"]
    d = np.repeat(np.arange(12), 3)
    r = cal.cal_stats(-np.log1p(np.full(36, 1e5) / 1000), d, np.zeros(36), np.full(36, 1e5))
    ck["cal_zero_realised_passes"] = r["pass"] and r["ratio_of_sums"] == 0.0 and r["analytic"]["p"] < 0.001
    r = cal.cal_stats(np.zeros(36), d, np.full(36, 5e4), np.full(36, 5e4))
    ck["cal_exact_fails"] = r["fail"] and not r["pass"] and abs(r["ratio_of_sums"] - 1) < 1e-9
    r = cal.cal_stats(C.lr(np.full(36, 1.0), np.zeros(36)), d, np.full(36, 1.0), np.zeros(36))   # est 0: no division
    ck["cal_zero_est_finite"] = r["median"] is not None and math.isfinite(r["median"])
    ck["sign_test_tiny"] = C.sign_test_de(np.array([1.0]), np.array([0]), 0.0)["p"] is None
    r = cal.net_stats(np.full(36, 1e5), np.full(36, 1e5), np.zeros(36), d)
    ck["net_identical_not_pass"] = (not r["pass"]) and r["mean_gain"] == 0.0
    r = cal.net_stats(np.full(36, 1e5), np.full(36, 1e3), np.zeros(36), d)
    ck["net_smaller_passes"] = r["pass"]
    bk = np.array(["young"] * 40 + ["old"] * 40)
    dd = np.r_[np.arange(40) // 4, 100 + np.arange(40) // 4]
    r = decay.decay_stats(np.ones(20), np.array(["old"] * 20), np.arange(20))
    ck["decay_empty_bucket"] = r["T"] is None and not r["pass"]
    r = decay.decay_stats(np.r_[np.ones(40), 0.01 * np.random.default_rng(0).normal(size=40)], bk, dd)
    ck["decay_full_decay_passes"] = r["pass"] and r["analytic"]["p"] < 0.01
    r = decay.decay_stats(np.r_[np.ones(40), np.ones(40) + 0.01 * np.random.default_rng(1).normal(size=40)], bk, dd)
    ck["decay_none_fails"] = r["fail"]
    r = decay.decay_stats(np.r_[np.ones(40), np.zeros(40)], bk, np.r_[np.zeros(40), 100 + np.arange(40) // 4])
    ck["decay_two_few_days"] = r["T"] is None
    r = oidrop.oidrop_stats(np.zeros(30), np.arange(30), np.zeros(30), np.ones(30))
    ck["oidrop_zero_passes"] = r["pass"] and r["share_zero"] == 1.0
    r = oidrop.oidrop_stats(np.full(30, 0.5), np.arange(30), np.full(30, 0.5), np.ones(30))
    ck["oidrop_half_fails"] = r["fail"]
    ck["rel_k_roundtrip"] = all(cal.rel_k(100 * math.exp((k + 0.5) * C.STEP), 100.0) == k for k in range(-40, 40))
    res = {"checks": ck}
    return _save("sanity", res)


if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        globals()[part]()
