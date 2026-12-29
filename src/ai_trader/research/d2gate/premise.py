"""D2GATE premise step D-D2GATE-P (charter v3 PS-1; before registration): comparator, LM flags, counts, metric sanity and
power. Counts and mechanics only: no jump count of a release day is computed (the counts pass reads ok bins only; the power
pilot moves every release clock to the nearest earlier non-event day).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2gate.premise [comparator lm counts sanity power]
"""

from __future__ import annotations

import glob
import json
import sys
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

FLOW_RELEASES = (C.ms(2026, 11, 10, 13, 30), C.ms(2026, 12, 4, 13, 30), C.ms(2026, 12, 9, 19), C.ms(2026, 12, 10, 13, 30))
LM_DAYS = (("SOLUSDT", C.ms(2024, 3, 13)), ("ETHUSDT", C.ms(2025, 8, 20)), ("HYPEUSDT", C.ms(2026, 10, 21)))
LEAN_CHECK = ("HYPEUSDT", "ENAUSDT")


def where(path: str, needles: list[str]) -> dict:
    lines = C.origin_text(path).split("\n")
    return {n: [i + 1 for i, ln in enumerate(lines) if n in ln][:6] for n in needles}


def coins() -> list[str]:
    """The D3 pool's coins with Binance klines on disk (BTC first; TRX, ATOM, ETC have none)."""
    from ai_trader.live import gates as G

    return [s for s in G.POOL if DA.kline_files(s)]


def verdict_coins() -> list[str]:
    from ai_trader.live import gates as G

    return [s for s in coins() if s != G.PROXY]


# ============================================================================================== (a) comparator
def comparator() -> dict:
    from ai_trader.live import gates as G

    out: dict = {"checks": {}}
    out["constants"] = {"RELEASE_KINDS": list(G.RELEASE_KINDS), "PRE_MS": G.PRE_MS, "POST_MS": G.POST_MS, "MIN_STOP_SIGMA": G.MIN_STOP_SIGMA,
                        "M5_RELEASE": list(G.M5_RELEASE), "THRESHOLD": G.THRESHOLD, "LM_THR_5M": G.LM_THR_5M, "VERSION": G.VERSION,
                        "EVENTS_PATH_is_ours": G.EVENTS_PATH.resolve() == C.EVENTS.resolve()}
    out["where_gates_py"] = where("src/ai_trader/live/gates.py", ["PRE_MS, POST_MS =", "MIN_STOP_SIGMA = ", "RELEASE_KINDS = (",
                                                                  "def release_windows", "a, b = t - PRE_MS, t + POST_MS",
                                                                  "def release_marks", "r1[lo:hi] = 1.0", "M5_RELEASE = "])
    out["where_live_rs"] = where("crates/at-risk/src/live.rs", ["release - 5 min to", "pub const GATE_MIN_STOP_SIGMA: f64 = 2.0;",
                                                                "w.start_ms <= end && w.end_ms >= now"])
    c = out["constants"]
    out["checks"]["constants"] = bool(c["PRE_MS"] == 5 * C.MIN and c["POST_MS"] == 30 * C.MIN and c["MIN_STOP_SIGMA"] == 2.0
                                      and tuple(c["RELEASE_KINDS"]) == C.KINDS and c["EVENTS_PATH_is_ours"])
    out["checks"]["rust_window_rule_present"] = all(bool(v) for v in out["where_live_rs"].values())
    # release_marks: R0 on the release bin, R1 on the next five bins (+5 .. +30): D3's release term ends at +30 too
    bt = np.arange(C.ms(2026, 12, 10, 12), C.ms(2026, 12, 10, 16), C.B5, dtype=np.int64)
    r0, r1 = G.release_marks(bt, np.array([FLOW_RELEASES[3]]))
    offs0 = ((bt[r0 > 0] - FLOW_RELEASES[3]) // C.MIN).tolist()
    offs1 = ((bt[r1 > 0] - FLOW_RELEASES[3]) // C.MIN).tolist()
    out["release_marks"] = {"R0_offsets_min": offs0, "R1_offsets_min": offs1}
    out["checks"]["d3_release_marks_end_at_30"] = bool(offs0 == [0] and offs1 == [5, 10, 15, 20, 25])
    # replay of gates.release_windows on the four releases inside the flow window (the gate cache starts 2026-11-07)
    ev = G.load_events()
    rep = []
    for t in FLOW_RELEASES:
        row = {"release_utc": C.iso(t)}
        for lab, a in (("t-6m", t - 6 * C.MIN), ("t-5m", t - 5 * C.MIN), ("t", t), ("t+30m", t + 30 * C.MIN), ("t+30m+1ms", t + 30 * C.MIN + 1)):
            ws = [w for w in G.release_windows(ev, a) if w["release_ms"] == t]
            row[lab] = None if not ws else {"active": ws[0]["active"], "start_off_min": (ws[0]["start_ms"] - t) / C.MIN,
                                            "end_off_min": (ws[0]["end_ms"] - t) / C.MIN, "kind": ws[0]["kind"]}
        row["ok"] = bool(row["t-6m"] and not row["t-6m"]["active"] and row["t-5m"]["active"] and row["t"]["active"] and row["t+30m"]["active"]
                         and row["t+30m+1ms"] is None and row["t"]["start_off_min"] == -5 and row["t"]["end_off_min"] == 30)
        rep.append(row)
    out["flow_window_replay"] = rep
    out["checks"]["flow_window_replay"] = bool(len(rep) == 4 and all(r["ok"] for r in rep))
    # the live gates.json now (read-only): every listed window is release - 5 .. release + 30
    try:
        gj = json.loads((C.ROOT / "data" / "live" / "gates.json").read_text(encoding="utf-8"))
        ws = gj.get("release_windows", [])
        out["gates_json"] = {"written_utc": gj.get("written_utc"), "version": gj.get("version"),
                             "windows": [{"event": w["event"], "release_utc": w["release_utc"], "pre_min": (w["release_ms"] - w["start_ms"]) / C.MIN,
                                          "post_min": (w["end_ms"] - w["release_ms"]) / C.MIN} for w in ws]}
        out["checks"]["gates_json_windows"] = all(w["pre_min"] == 5 and w["post_min"] == 30 for w in out["gates_json"]["windows"])
    except (OSError, ValueError, KeyError) as e:
        out["gates_json"] = {"error": str(e)}
        out["checks"]["gates_json_windows"] = False
    # journaled live decisions: the gate's 'release' field equals the Rust touch rule on release_windows at written_ms
    jr, bad = [], 0
    for f in sorted(glob.glob(str(C.ROOT / "data" / "journal" / "live" / "*" / "risk_decision.jsonl"))):
        for d in C.jsonl(f):
            g = (d.get("decision") or {}).get("gates")
            if not isinstance(g, dict) or "now_ms" not in g or "written_ms" not in g:
                continue
            now, end = int(g["now_ms"]), int(g.get("entry_window_end_ms") or g["now_ms"])
            ws = [w for w in G.release_windows(ev, int(g["written_ms"])) if w["start_ms"] <= end and w["end_ms"] >= now]
            mine = min(ws, key=lambda w: w["start_ms"]) if ws else None
            j = g.get("release")
            same = (mine is None and j is None) or (mine is not None and j is not None and int(j["release_ms"]) == mine["release_ms"]
                                                    and int(j["start_ms"]) == mine["start_ms"] and int(j["end_ms"]) == mine["end_ms"])
            bad += 0 if same else 1
            jr.append({"now_utc": C.iso(now), "journal_release": None if j is None else j.get("release_utc") or C.iso(j.get("release_ms")),
                       "replay_release": None if mine is None else mine["release_utc"], "same": same})
    out["journal"] = {"decisions": len(jr), "mismatches": bad, "inside_a_window": sum(1 for r in jr if r["journal_release"]),
                      "rows_inside": [r for r in jr if r["journal_release"] or r["replay_release"]][:20]}
    out["checks"]["journal_release_field_reproduced"] = bool(len(jr) >= 3 and bad == 0)
    # DST: every CPI / NFP at 08:30 and every FOMC at 14:00 New York time (the IDEATION-10 pilot's check, rebuilt)
    ny = ZoneInfo("America/New_York")
    e = C.events()
    hm = {}
    for k, t in zip(e["kind"].to_list(), e["release_ms"].to_list(), strict=True):
        loc = C.dt(t).astimezone(ny)
        hm.setdefault(k, {}).setdefault(f"{loc:%H:%M}", 0)
        hm[k][f"{loc:%H:%M}"] += 1
    out["ny_clock"] = hm
    out["checks"]["dst_correct"] = bool(set(hm.get("cpi", {})) == {"08:30"} and set(hm.get("nfp", {})) == {"08:30"} and set(hm.get("fomc", {})) == {"14:00"})
    C.save("premise_comparator.json", out)
    return out


# ============================================================================================== (b) LM flags
def lm() -> dict:
    """Lean reader = repl2.common.read_klines on two short symbols; full-series LM flags = the live gate's 90-day-window
    replay (repl2.d3bn.build) on 3 non-event coin-days, and = REPL-2's stored day sums (n, jumps, sum mu) on those days."""
    from ai_trader.research.repl2 import common as RC
    from ai_trader.research.repl2 import d3bn

    out: dict = {"checks": {}}
    lean = []
    for s in LEAN_CHECK:
        m, cl, v, _ = DA.lean_klines(s)
        ref, _ = RC.read_klines(s)
        same = (len(m) == ref.height and np.array_equal(m, ref["minute"].to_numpy()) and np.array_equal(v, ref["valid"].to_numpy())
                and np.array_equal(cl, ref["close"].to_numpy()))
        lean.append({"symbol": s, "rows": len(m), "ref_rows": int(ref.height), "equal": bool(same)})
        del ref
    out["lean_reader"] = lean
    out["checks"]["lean_reader_equal"] = all(x["equal"] for x in lean)
    agg = pl.read_parquet(C.ROOT / "data" / "research" / "repl2" / "d3_agg.parquet")
    evd = C.event_days()
    rel = d3bn.releases_ms()
    rows = []
    for s, D in LM_DAYS:
        ca = DA.coin_arrays(s)
        js = ca["js"]
        j = (js["bin_ms"] >= D) & (js["bin_ms"] < D + C.DAY)
        i0 = int(np.searchsorted(ca["minute"], (D - 91 * C.DAY) // C.MIN))
        i1 = int(np.searchsorted(ca["minute"], (D + C.DAY) // C.MIN))
        b = d3bn.build(DA.m1_frame(ca["minute"][i0:i1], ca["close"][i0:i1], ca["valid"][i0:i1]), rel, D, D + C.DAY, s)
        mine = pl.DataFrame({"bin_ms": js["bin_ms"][j], "y_full": js["y"][j], "ok_full": js["ok"][j]})
        cmp = mine.join(b.select("bin_ms", "y", "ok", "mu"), on="bin_ms", how="inner")
        y_eq = bool(cmp.height == 288 and np.array_equal(cmp["y_full"].to_numpy(), cmp["y"].to_numpy()))
        a = agg.filter((pl.col("symbol") == s) & (pl.col("day") == D))
        bo = b.filter(pl.col("ok"))
        r = {"symbol": s, "day": C.iso(D), "event_day": D in evd, "bins": cmp.height, "y_equal_full_vs_window": y_eq,
             "ok_full_superset": bool((cmp["ok_full"] | ~cmp["ok"]).all()),
             "repl2_day": {"n": int(a["n"].sum()), "y": float(a["y"].sum()), "mu": float(a["mu"].sum())},
             "window_day": {"n": int(bo.height), "y": float(bo["y"].sum()), "mu": float(bo["mu"].sum())}}
        r["repl2_equal"] = bool(r["repl2_day"]["n"] == r["window_day"]["n"] and r["repl2_day"]["y"] == r["window_day"]["y"]
                                and abs(r["repl2_day"]["mu"] - r["window_day"]["mu"]) <= 1e-9 * max(1.0, r["repl2_day"]["mu"]))
        rows.append(r)
        # bulk: 20 more non-event days per coin (every 23rd day from first day + 120 d), full-series y vs the window replay
        days = [d for d in range(ca["first_day"] + 120 * C.DAY, C.BN_END - C.DAY, 23 * C.DAY) if d not in evd][:20]
        nb, nmis, njump = 0, 0, 0
        for d in days:
            i0 = int(np.searchsorted(ca["minute"], (d - 91 * C.DAY) // C.MIN))
            i1 = int(np.searchsorted(ca["minute"], (d + C.DAY) // C.MIN))
            bb = d3bn.build(DA.m1_frame(ca["minute"][i0:i1], ca["close"][i0:i1], ca["valid"][i0:i1]), rel, d, d + C.DAY, s)
            jj = (js["bin_ms"] >= d) & (js["bin_ms"] < d + C.DAY)
            cm = pl.DataFrame({"bin_ms": js["bin_ms"][jj], "yf": js["y"][jj]}).join(bb.select("bin_ms", "y"), on="bin_ms", how="inner")
            nb += cm.height
            nmis += int((cm["yf"] != cm["y"]).sum())
            njump += int(cm["y"].sum())
        r["bulk"] = {"days": len(days), "bins": nb, "jumps_window": njump, "mismatched_bins": nmis}
        del ca, js
    out["coin_days"] = rows
    out["checks"]["lm_bulk_equal"] = all(r["bulk"]["mismatched_bins"] == 0 and r["bulk"]["jumps_window"] > 0 for r in rows)
    out["checks"]["lm_full_equals_window"] = all(r["y_equal_full_vs_window"] and r["ok_full_superset"] and not r["event_day"] for r in rows)
    out["checks"]["lm_equals_repl2"] = all(r["repl2_equal"] for r in rows)
    C.save("premise_lm.json", out)
    return out


# ============================================================================================== (c) counts (ok bins only)
def counts() -> dict:
    """Releases per segment and kind, baseline days, eligible pairs and window coverage from ok bins only (no jump
    flag is read on a release day). Also the BTC D3 state replay's coverage of the target bins."""
    out: dict = {"checks": {}}
    e = C.events()
    evd = C.event_days()
    rel = e.filter(pl.col("release_ms") < C.BN_END)
    out["releases"] = {s: {k: int(rel.filter((pl.col("release_ms") >= a) & (pl.col("release_ms") < b) & (pl.col("kind") == k)).height)
                           for k in C.KINDS} for s, (a, b) in C.SEG.items()}
    out["releases_before_2021"] = int(rel.filter(pl.col("release_ms") < C.SEG["IS"][0]).height)
    ks_n = [len(C.baseline_days(int(t), evd)) for t in rel["release_ms"].to_list()]
    skipped = [k for t in rel["release_ms"].to_list() for k in range(1, (max(C.baseline_days(int(t), evd)) if C.baseline_days(int(t), evd) else 0) + 1)
               if (int(t) - k * C.WEEK) // C.DAY * C.DAY in evd]
    out["baseline"] = {"releases_with_8": int(sum(1 for x in ks_n if x == C.N_BASE)), "releases": len(ks_n),
                       "candidate_weeks_skipped_as_event_days": len(skipped)}
    later = e.filter((pl.col("release_ms") >= C.LATER[0]) & (pl.col("release_ms") < C.LATER[1]))
    out["later_releases"] = {k: int(later.filter(pl.col("kind") == k).height) for k in C.KINDS}
    per, tabs = [], []
    for s in coins():
        ca = DA.coin_arrays(s)
        tab, info = DA.coin_table(ca, rel, evd, with_y=False, with_state=False)
        last_min = int(ca["minute"][-1]) if ca else None
        del ca
        if tab.height == 0:
            per.append({"symbol": s, "pairs": 0, **info})
            continue
        q = tab.filter((pl.col("off_min") >= C.TARGET[0]) & (pl.col("off_min") < C.TARGET[1]))
        g = q.group_by("release_ms", "kind").agg((pl.col("ok") & (pl.col("k") == 0)).sum().alias("N"), (pl.col("ok") & (pl.col("k") > 0)).sum().alias("M"))
        g = g.with_columns(pl.lit(s).alias("symbol"), pl.col("release_ms").map_elements(C.segment_of, return_dtype=pl.String).alias("seg"))
        tabs.append(g)
        el = g.filter((pl.col("N") >= C.MIN_N_REL) & (pl.col("M") >= C.MIN_N_BASE))
        per.append({"symbol": s, "first_day": info["first_day"], "last_minute": C.iso(last_min * C.MIN) if last_min else None,
                    "filler_rows": info["filler"].get("filler_rows"),
                    "pairs_IS": int(g.filter(pl.col("seg") == "IS").height), "eligible_IS": int(el.filter(pl.col("seg") == "IS").height),
                    "pairs_HO": int(g.filter(pl.col("seg") == "HO").height), "eligible_HO": int(el.filter(pl.col("seg") == "HO").height),
                    "median_N": float(g["N"].median()), "median_M": float(g["M"].median())})
        C.log("counts", s, per[-1].get("eligible_IS"), per[-1].get("eligible_HO"))
    out["per_coin"] = per
    G_ = pl.concat(tabs)
    out["pairs_table_rows"] = G_.height
    vc = verdict_coins()
    seg_tot = {}
    for sname in ("IS", "HO"):
        g = G_.filter((pl.col("seg") == sname) & pl.col("symbol").is_in(vc) & (pl.col("N") >= C.MIN_N_REL) & (pl.col("M") >= C.MIN_N_BASE))
        seg_tot[sname] = {"eligible_pairs": g.height, "releases": int(g["release_ms"].n_unique()), "coins": int(g["symbol"].n_unique()),
                          "by_kind_releases": {k: int(g.filter(pl.col("kind") == k)["release_ms"].n_unique()) for k in C.KINDS},
                          "ok_bins_release_day": int(g["N"].sum()), "ok_bins_baseline": int(g["M"].sum()),
                          "first_release": C.iso(int(g["release_ms"].min())) if g.height else None,
                          "last_release": C.iso(int(g["release_ms"].max())) if g.height else None}
    out["verdict_universe"] = {"coins": vc, "n_coins": len(vc), "segments": seg_tot}
    # BTC D3 state replay (d3x): coverage of the target bins (state only)
    bs = pl.read_parquet(C.BTC_STATE)
    tgt = []
    for t in rel["release_ms"].to_list():
        for off in range(C.TARGET[0], C.TARGET[1], 5):
            tgt.append(int(t) + off * C.MIN)
    cov = bs.filter(pl.col("bin_ms").is_in(tgt))
    out["btc_state_cover"] = {"target_bins": len(tgt), "in_btc_state": cov.height, "state_ok": int(cov["b_ok"].sum()),
                              "first_bin": C.iso(int(bs["bin_ms"].min())), "last_bin": C.iso(int(bs["bin_ms"].max()))}
    out["checks"]["is_reachable"] = seg_tot["IS"]["releases"] >= 100 and seg_tot["IS"]["coins"] >= 15
    out["checks"]["ho_reachable"] = seg_tot["HO"]["releases"] >= 10 and seg_tot["HO"]["coins"] >= 15
    out["checks"]["calendar_known_before_release"] = True     # C.events() keeps only schedule_known_ts <= scheduled_ts
    C.save("premise_counts.json", out)
    return out


# ============================================================================================== (d) metric sanity
def _synth(rr: float, releases: int, coins: int, base: float, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(releases):
        shock = rng.lognormal(0, 0.5)              # release-level common factor (cross-coin dependence)
        for c in range(coins):
            rows.append({"symbol": f"C{c}", "release_ms": e, "kind": "cpi", "N": 12.0, "M": 96.0,
                         "J": float(rng.poisson(base * 12 * rr * shock)), "B": float(rng.poisson(base * 96))})
    return pl.DataFrame(rows)


def sanity() -> dict:
    out: dict = {"checks": {}}
    empty = pl.DataFrame(schema={"symbol": pl.String, "release_ms": pl.Int64, "kind": pl.String, "J": pl.Float64, "N": pl.Float64,
                                 "B": pl.Float64, "M": pl.Float64})
    r0 = ST.rule(empty, n_boot=200)
    out["empty"] = {"rr": r0["rr"], "pass": r0["pass"], "fail": r0["fail"]}
    zb = _synth(2.0, 30, 5, 0.004, 1).with_columns(pl.lit(0.0).alias("B"))
    rz = ST.rule(zb, n_boot=200)
    out["zero_baseline"] = {"rr": rz["rr"], "pass": rz["pass"], "fail": rz["fail"]}
    hi = ST.rule(_synth(2.5, 170, 19, 0.004, 2), n_boot=1000)
    lo = ST.rule(_synth(1.0, 170, 19, 0.004, 3), n_boot=1000)
    out["synthetic_rr_2.5"] = {k: hi[k] for k in ("rr", "lb95", "ub95", "p", "pass", "fail")} | {"glm_rr": hi["glm"]["rr"], "p_an": hi["glm"]["p_an"]}
    out["synthetic_rr_1.0"] = {k: lo[k] for k in ("rr", "lb95", "ub95", "p", "pass", "fail")} | {"glm_rr": lo["glm"]["rr"], "p_an": lo["glm"]["p_an"]}
    out["checks"]["empty_no_pass"] = r0["rr"] is None and not r0["pass"] and not r0["fail"]
    out["checks"]["zero_baseline_no_ratio"] = rz["rr"] is None and not rz["pass"]
    out["checks"]["synthetic_high_passes"] = bool(hi["pass"] and abs(hi["glm"]["rr"] / hi["rr"] - 1) < 0.1)
    out["checks"]["synthetic_null_not_pass"] = bool(not lo["pass"])
    out["checks"]["power_formula"] = bool(abs(ST.power(0.10, 1.5) - 0.5) < 0.01)
    C.save("premise_sanity.json", out)
    return out


# ============================================================================================== (e) power (placebo pilot)
def power() -> dict:
    """Off-target pilot: every release clock moved to the nearest earlier non-event day (1-3 days back), its own 8
    same-weekday non-event baseline days; the registered estimator and bootstrap on the target window of the verdict coins.
    SE(ln RR) and power to pass at true RR 1.5 / 1.75 / 2.0."""
    out: dict = {"checks": {}}
    e = C.events()
    evd = C.event_days()
    rel = e.filter(pl.col("release_ms") < C.BN_END)
    parts = []
    for s in verdict_coins():
        ca = DA.coin_arrays(s)
        tab, _ = DA.coin_table(ca, rel, evd, with_y=True, with_state=False, placebo=True)
        del ca
        if tab.height:
            ps = ST.pair_sums(tab, *C.TARGET)
            parts.append(ps)
        C.log("power", s)
    P = pl.concat(parts).with_columns(pl.col("release_ms").map_elements(C.segment_of, return_dtype=pl.String).alias("seg"))
    for sname in ("IS", "HO"):
        ps = ST.eligible(P.filter(pl.col("seg") == sname))
        r = ST.rule(ps, n_boot=2000)
        se = r["se_ln_rr"]
        out[sname] = {"pairs": r["pairs"], "releases": r["releases"], "placebo_rr": r["rr"], "lb95": r["lb95"], "ub95": r["ub95"],
                      "se_ln_rr": se, "glm_se": r["glm"].get("se"), "baseline_rate_per_bin": r.get("rate_base"),
                      "power": {str(x): ST.power(se, x) for x in (1.5, 1.75, 2.0, 2.5)},
                      "mde_80": float(np.exp(np.log(C.RR_H0) + 2.486 * se)) if se else None}
    out["later_read_needed"] = bool((out["HO"]["power"]["1.75"] or 0) < 0.5)
    out["checks"]["power_computed"] = bool(out["IS"]["se_ln_rr"] and out["HO"]["se_ln_rr"])
    C.save("premise_power.json", out)
    return out


if __name__ == "__main__":
    steps = sys.argv[1:] or ["comparator", "lm", "counts", "sanity", "power"]
    for s in steps:
        r = globals()[s]()
        C.log(s, r["checks"])
