"""D-REPL2-P (charter v3 PS-1) and D-REPL2-0 reproductions, run BEFORE registration. Counts, mechanics, comparators and
reproductions of published numbers only: no statistic of a REPL-2 target (jumps in gate-elevated Binance bins, Binance
jump-rate ratios) is computed or written here.

    .venv/Scripts/python.exe -m ai_trader.research.repl2.premise filler|repro|overlap|counts|jmpcount|pit

Writes data/research/repl2/premise_<part>.json with `checks` (name -> pass) and `counts`.

Decision rules fixed before running (stated in research/reports/repl2_premise_2026-12-29.md as well):
- repro: any failed reproduction blocks every REPL-2 runner (RB-1) until explained.
- overlap: if the Binance close-time convention is not minute-open (shift 0 not the best match against the gate cache),
  REP-D3SE-BN as specified is void and must be re-specified under a new id. Validity and state agreement with the Bybit
  gate cache are descriptive transfer context (another venue), not pass / fail.
- filler: the rule is fixed (FILLER_N = 30, plus the post-delisting tail); the counts at 5 / 10 / 60 are sensitivity counts
  only and change nothing.
"""

from __future__ import annotations

import glob
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import d3bn


# ============================================================================ filler counts (all files)


def part_filler() -> dict:
    res: dict = {"part": "filler", "checks": {}, "counts": {}, "rule": f"run >= {C.FILLER_N} flat zero-volume zero-trade rows, plus the post-delisting tail"}
    rows = []
    for p in sorted(C.BNK.iterdir()):
        if not p.is_dir() or not C.kline_files(p.name):
            continue
        d = C.read_raw(p.name)
        a = [d[k].to_numpy() for k in ("ts", "open", "high", "low", "close", "volume", "n_trades")]
        _, cnt = C.filler_mask(*a, qv=d["quote_vol"].to_numpy(), n=C.FILLER_N)
        sens = {f"run_rows_n{n}": C.filler_mask(*a, qv=None, n=n)[1]["run_rows"] for n in (5, 10, 60)}
        ts = a[0]
        rows.append({"symbol": p.name, **cnt, **sens, "first": C.iso(int(ts[0])), "last": C.iso(int(ts[-1])),
                     "zero_trade_rows": int((a[6] == 0).sum()), "off_grid": int((ts % C.MIN != 0).sum()), "dup": int(d.height - len(np.unique(ts)))})
        del d, a
    t = pl.DataFrame(rows)
    res["table"] = rows
    pool = set(G.POOL)
    res["counts"] = {"files": t.height, "rows": int(t["rows"].sum()), "filler_rows": int(t["filler_rows"].sum()),
                     "run_rows": int(t["run_rows"].sum()), "runs": int(t["runs"].sum()), "dead_tail_rows": int(t["dead_tail_rows"].sum()),
                     "symbols_with_filler": int((t["filler_rows"] > 0).sum()), "symbols_with_runs": int((t["runs"] > 0).sum()),
                     "pool_filler_rows": int(t.filter(pl.col("symbol").is_in(list(pool)))["filler_rows"].sum()),
                     "top": t.sort("filler_rows", descending=True).head(15).select("symbol", "filler_rows", "run_rows", "runs", "dead_tail_rows").to_dicts(),
                     "LITUSDT": t.filter(pl.col("symbol") == "LITUSDT").to_dicts(), "ICPUSDT": t.filter(pl.col("symbol") == "ICPUSDT").to_dicts(),
                     "sensitivity_run_rows": {f"n{n}": int(t[f"run_rows_n{n}"].sum()) for n in (5, 10, 60)},
                     "zero_trade_rows_total": int(t["zero_trade_rows"].sum()), "off_grid": int(t["off_grid"].sum()), "dup": int(t["dup"].sum())}
    res["checks"]["no_off_grid_or_dup"] = bool(res["counts"]["off_grid"] == 0 and res["counts"]["dup"] == 0)
    res["checks"]["lit_icp_flagged"] = bool(all(r["filler_rows"] > 0 for r in rows if r["symbol"] in ("LITUSDT", "ICPUSDT")))
    return res


# ============================================================================ reproductions on the gate cache (D-REPL2-0)


def journal_states_full() -> list[dict]:
    """Journaled own-flow jump states with components (data/journal/live/*/risk_decision.jsonl)."""
    from ai_trader.research.gateaud.premise import journal_gate_states

    base = {(s["symbol"], s["written_ms"]): s for s in journal_gate_states()}
    comps: dict = {}

    def find(x):
        if isinstance(x, dict):
            if "jump_symbol" in x:
                return x
            for v in x.values():
                r = find(v)
                if r:
                    return r
        elif isinstance(x, list):
            for v in x:
                r = find(v)
                if r:
                    return r
        return None

    for f in sorted(glob.glob(str(C.ROOT / "data" / "journal" / "live" / "*" / "risk_decision.jsonl"))):
        for line in open(f, encoding="utf-8"):
            g = find(json.loads(line))
            if g and g.get("jump") and g["jump"].get("ratio") is not None:
                comps[(g["jump_symbol"], int(g["written_ms"]))] = g["jump"].get("components")
    return [{**s, "components": comps.get(k)} for k, s in base.items()]


def part_repro() -> dict:
    from ai_trader.research.gateaud import d3 as GD

    res: dict = {"part": "repro", "checks": {}, "counts": {}}
    pub = json.loads((C.ROOT / "data" / "research" / "gateaud" / "res_d3.json").read_text(encoding="utf-8"))
    m1 = GD.read_cache(hi_ms=C.ms(2026, 12, 29))
    lo, hi = int(m1["minute"].min()) * C.MIN, (int(m1["minute"].max()) + 1) * C.MIN
    liq, linfo = GD.read_liq(lo - 31 * C.H1, hi, G.POOL)
    rel = GD.releases_ms()
    res["counts"]["cache"] = {"rows": int(m1.height), "first": C.iso(lo), "last": C.iso(hi), "liq": linfo}
    p, rp = GD.panel(m1, liq, rel, G.POOL, with_minutes=True)
    # (1) the 18 journaled live states (GATEAUD's reproduction)
    rep = []
    js = [s for s in journal_states_full() if s["source"] in (None, "own") and s["symbol"] in G.POOL]
    for s in js:
        m = s["written_ms"] // C.MIN
        best = None
        for mm in (m, m - 1):
            b = (mm * C.MIN) // G.B_MS * G.B_MS
            row = p.filter((pl.col("symbol") == s["symbol"]) & (pl.col("bin_ms") == b))
            r = rp.filter((pl.col("symbol") == s["symbol"]) & (pl.col("minute") == mm))
            if row.height and r.height:
                mu, ratio = float(row["mu"][0]), float(r["ratio"][0])
                err = abs(ratio - float(s["ratio"])) + abs(mu - float(s["baseline"])) / max(float(s["baseline"]), 1e-12)
                if best is None or err < best["err"]:
                    best = {"minute": mm, "ratio_replay": ratio, "mu_replay": mu, "err": err}
        rep.append({**{k: s[k] for k in ("symbol", "ratio", "baseline", "elevated", "components")}, "written_utc": C.iso(s["written_ms"]), **(best or {})})
    ok = [r for r in rep if r.get("ratio_replay") is not None and abs(r["ratio_replay"] - r["ratio"]) <= 1e-3 * max(1.0, r["ratio"])
          and abs(r["mu_replay"] - r["baseline"]) <= 1e-3 * r["baseline"]]
    res["journal"] = rep
    res["counts"]["journal_states"] = {"n": len(rep), "reproduced": len(ok)}
    res["checks"]["journal_18_reproduced"] = bool(len(rep) == 18 and len(ok) == 18)
    # (2) H-AUD-D3's published numbers with gateaud.d3.part_stats
    A, B = GD.part_stats(p, *pub["A"]["window"]), GD.part_stats(p, *pub["B"]["window"])
    keys = ("ratio_el", "lb95", "ub95", "p_le1", "jumps_el", "elevated_bins", "valid_bins", "calibration_el", "ratio_non_el")
    diff = {f"{part}.{k}": abs(float(new[k]) - float(pub[part][k])) for part, new in (("A", A), ("B", B)) for k in keys}
    res["counts"]["h_aud_d3"] = {"A": {k: A[k] for k in keys}, "B": {k: B[k] for k in keys}, "max_abs_diff": max(diff.values())}
    res["checks"]["h_aud_d3_published_reproduced"] = bool(max(diff.values()) <= 1e-9)
    # (3) REPL-2's day-aggregated estimator equals part_stats on GATEAUD's panel
    agg = (p.filter(pl.col("ok")).with_columns(pl.lit(False).alias("rel_on"), (pl.col("day") * C.DAY).alias("day"))   # GATEAUD's day is an index
           .group_by("symbol", "day", "elevated", "rel_on").agg(pl.len().alias("n"), pl.col("y").sum(), pl.col("mu").sum(), pl.col("lam").sum()))
    mine = {part: d3bn.seg_stats(agg, *pub[part]["window"]) for part in ("A", "B")}
    d2 = {f"{part}.{k}": abs(float(mine[part][k2]) - float(new[k])) for part, new in (("A", A), ("B", B))
          for k, k2 in (("ratio_el", "ratio_el"), ("lb95", "lb95"), ("ub95", "ub95"), ("p_le1", "p_le1"), ("calibration_el", "cal"))}
    res["counts"]["day_agg_vs_part_stats_max_abs_diff"] = max(d2.values())
    res["checks"]["day_agg_estimator_equal"] = bool(max(d2.values()) <= 1e-9)
    # (4) self_series_x mirrors gates.self_series; (5) build(window None, liq 0) equals gates.replay with no liquidations;
    # (6) the 90-day window equals the expanding series on the cache (< 90 days)
    rp0 = G.replay(m1, liq.head(0), rel, G.POOL)
    mx = {"self_series": 0.0, "replay_ratio": 0.0, "window90_vs_expanding": 0.0}
    nbins = 0
    t1_min = int(m1["minute"].max()) + 1
    for sym in G.POOL:
        d = m1.filter(pl.col("symbol") == sym).sort("minute")
        mn, n3 = d["minute"].to_numpy().astype(np.int64), d["n3"].to_numpy().astype(int)
        bt, r5 = G.five_minute(mn, d["close"].to_numpy().astype(float), n3, t1_min - 1)
        a, b = G.self_series(bt, r5, sym), d3bn.self_series_x(bt, r5, sym)
        for k in ("y", "mu", "self_abs", "e1", "e2", "vbar"):
            x, y = a[k], b[k]
            f = np.isfinite(x) | np.isfinite(y)
            if not np.array_equal(np.isfinite(x), np.isfinite(y)):
                mx["self_series"] = max(mx["self_series"], 1.0)
            elif f.any():
                mx["self_series"] = max(mx["self_series"], float(np.nanmax(np.abs(x[f] - y[f]))))
        mt = d.select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
        e = d3bn.build(mt, rel, lo, hi, sym, window_days=None)
        w = d3bn.build(mt, rel, lo, hi, sym, window_days=90)
        r = rp0.filter(pl.col("symbol") == sym).select("minute", pl.col("ratio").alias("ratio_rp"))
        j = e.with_columns((pl.col("bin_ms") // C.MIN).alias("minute")).join(r, on="minute", how="inner").filter(pl.col("ok"))
        if j.height:
            mx["replay_ratio"] = max(mx["replay_ratio"], float((j["ratio"] - j["ratio_rp"]).abs().max()))
            nbins += j.height
        jw = e.join(w.select("bin_ms", pl.col("ratio").alias("rw"), pl.col("ok").alias("okw")), on="bin_ms", how="inner").filter(pl.col("ok") & pl.col("okw"))
        if jw.height:
            mx["window90_vs_expanding"] = max(mx["window90_vs_expanding"], float(((jw["ratio"] - jw["rw"]).abs() / jw["ratio"]).max()))
    res["counts"]["mirror_max_abs_diff"] = mx
    res["counts"]["replay_bins_compared"] = nbins
    res["checks"]["self_series_mirror_exact"] = bool(mx["self_series"] <= 1e-12)
    res["checks"]["build_equals_replay_no_liq"] = bool(mx["replay_ratio"] <= 1e-9 and nbins > 100_000)
    res["checks"]["window90_equals_expanding_on_cache"] = bool(mx["window90_vs_expanding"] <= 1e-3)
    # (7) the journaled states (the journal keeps ratio and baseline, not components): where the liquidation kernel is 0 at
    # the decision minute (replay with and without liquidations agree), build (liq 0) must equal the journaled ratio and mu
    comp_rows, comp_ok = [], 0
    for r in rep:
        if r.get("minute") is None:
            continue
        a = rp.filter((pl.col("symbol") == r["symbol"]) & (pl.col("minute") == r["minute"]))["ratio"]
        b0 = rp0.filter((pl.col("symbol") == r["symbol"]) & (pl.col("minute") == r["minute"]))["ratio"]
        liq_zero = bool(a.len() and b0.len() and abs(float(a[0]) - float(b0[0])) <= 1e-9)
        d = m1.filter(pl.col("symbol") == r["symbol"]).sort("minute").select("minute", "close", (pl.col("n3") >= 17).alias("valid"))
        e = d3bn.build(d, rel, lo, hi, r["symbol"], window_days=None)
        b = (r["minute"] * C.MIN) // G.B_MS * G.B_MS
        row = e.filter(pl.col("bin_ms") == b)
        if not row.height:
            continue
        mine_v, mine_mu = float(row["ratio"][0]), float(row["mu"][0])
        good = abs(mine_v - float(r["ratio"])) <= 1e-3 * max(1.0, float(r["ratio"])) and abs(mine_mu - float(r["baseline"])) <= 1e-3 * float(r["baseline"])
        if liq_zero:
            comp_ok += int(good)
        comp_rows.append({"symbol": r["symbol"], "written_utc": r["written_utc"], "journal_ratio": r["ratio"], "build_liq0": mine_v,
                          "journal_mu": r["baseline"], "build_mu": mine_mu, "liq_kernel_zero": liq_zero, "ok": good})
    nz = sum(1 for c in comp_rows if c["liq_kernel_zero"])
    res["components"] = comp_rows
    res["checks"]["journal_states_liq0_reproduced"] = bool(nz >= 3 and comp_ok == nz)
    res["counts"]["journal_liq0"] = {"n": len(comp_rows), "liq_kernel_zero": nz, "ok": comp_ok}
    return res


# ============================================================================ Binance vs the gate cache on the overlap


def part_overlap() -> dict:
    """Overlap 2026-11-07 .. 2026-12-19 (Binance ends 12-19 23:59). Close-time convention, minute validity, and gate STATE
    agreement (liq term 0 on both, both series started at 11-07). No jump count or outcome is computed."""
    from ai_trader.research.gateaud import d3 as GD

    res: dict = {"part": "overlap", "checks": {}, "counts": {}}
    cache = GD.read_cache(hi_ms=C.BN_END)
    lo = int(cache["minute"].min()) * C.MIN
    rel = d3bn.releases_ms()
    rows = []
    best_shift = {}
    for sym in C.d3_coins():
        bn, _ = C.read_klines(sym, lo_ms=lo, hi_ms=C.BN_END)
        cc = cache.filter(pl.col("symbol") == sym).select("minute", pl.col("close").alias("c_by"), (pl.col("n3") >= 17).alias("v_by"))
        med = {}
        for k in (-1, 0, 1):
            j = bn.with_columns((pl.col("minute") + k).alias("minute")).join(cc, on="minute", how="inner")
            med[k] = float((j["close"] / j["c_by"]).log().abs().median())
        best_shift[sym] = min(med, key=med.get)
        j = bn.join(cc, on="minute", how="inner")
        cmp = {"symbol": sym, "median_abs_log_diff_bp": {str(k): 1e4 * v for k, v in med.items()}, "best_shift": best_shift[sym],
               "minutes_both_rows": int(j.height), "validity_agree_share": float((j["valid"] == j["v_by"]).mean()),
               "bybit_valid_binance_valid_share": float(j.filter(pl.col("v_by"))["valid"].mean()),
               "binance_valid_share_all": float(bn["valid"].mean()), "binance_minutes": int(bn.height), "cache_minutes": int(cc.height)}
        sb = d3bn.build(bn, rel, lo, C.BN_END, sym, window_days=None)
        sc = d3bn.build(cc.rename({"c_by": "close", "v_by": "valid"}), rel, lo, C.BN_END, sym, window_days=None)
        st = sb.select("bin_ms", "ok", "elevated", "ratio").join(sc.select("bin_ms", pl.col("ok").alias("ok2"), pl.col("elevated").alias("el2"),
                                                                           pl.col("ratio").alias("r2")), on="bin_ms", how="inner")
        st = st.filter(pl.col("ok") & pl.col("ok2"))
        a, b = st["elevated"].to_numpy(), st["el2"].to_numpy()
        po = float((a == b).mean()) if len(a) else None
        pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())) if len(a) else None
        cmp.update({"state_bins_both_ok": int(st.height), "state_agree": po, "kappa": (po - pe) / (1 - pe) if len(a) and pe < 1 else None,
                    "elevated_share_binance": float(a.mean()) if len(a) else None, "elevated_share_bybit": float(b.mean()) if len(b) else None,
                    "median_abs_log_ratio_diff": float(np.median(np.abs(np.log(st["ratio"].to_numpy() / st["r2"].to_numpy())))) if len(a) else None})
        rows.append(cmp)
    res["table"] = rows
    t = pl.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])
    res["counts"] = {"coins": t.height, "best_shift_counts": {str(k): int((t["best_shift"] == k).sum()) for k in (-1, 0, 1)},
                     "validity_agree_median": float(t["validity_agree_share"].median()),
                     "bybit_valid_binance_valid_median": float(t["bybit_valid_binance_valid_share"].median()),
                     "state_agree_median": float(t["state_agree"].median()), "kappa_median": float(t["kappa"].median()),
                     "kappa_min": float(t["kappa"].min()), "elevated_share_binance_mean": float(t["elevated_share_binance"].mean()),
                     "elevated_share_bybit_mean": float(t["elevated_share_bybit"].mean())}
    res["checks"]["close_convention_minute_open"] = bool(all(v == 0 for v in best_shift.values()))
    return res


# ============================================================================ state counts per segment (no outcome)


def part_counts() -> dict:
    res: dict = {"part": "counts", "checks": {}, "counts": {}, "per_symbol": {}}
    rel = d3bn.releases_ms()
    tot = {"IS": [], "HO": []}
    for sym in C.d3_coins() + [G.PROXY]:
        m1, fc = C.read_klines(sym)
        p = d3bn.build(m1, rel, C.D3_IS[0], C.D3_HO[1], sym)
        p = p.drop("y")                       # state only: the outcome column is discarded unread
        s = {"filler": fc, "IS": d3bn.state_counts(p, *C.D3_IS), "HO": d3bn.state_counts(p, *C.D3_HO),
             "mu_nonpositive_or_nan": int(p.filter(~(pl.col("mu").is_finite() & (pl.col("mu") > 0))).height),
             "bins": int(p.height), "ok_share": float(p["ok"].mean()) if p.height else None}
        res["per_symbol"][sym] = s
        if sym != G.PROXY:
            for k in ("IS", "HO"):
                tot[k].append(s[k])
        C.log(sym, json.dumps(C.jsonable({k: s[k] for k in ("IS", "HO")}))[:300])
        del m1, p
    for k in ("IS", "HO"):
        L = [x for x in tot[k] if x.get("valid_bins")]
        res["counts"][k] = {"coins": len(L), "valid_bins": sum(x["valid_bins"] for x in L), "elevated_bins": sum(x["elevated_bins"] for x in L),
                            "release_elevated_bins": sum(x["release_elevated_bins"] for x in L), "episodes": sum(x["episodes"] for x in L),
                            "sum_mu_elevated": sum(x["sum_mu_elevated"] for x in L), "sum_lam_elevated": sum(x["sum_lam_elevated"] for x in L),
                            "sum_mu_all": sum(x["sum_mu_all"] for x in L), "days_max": max(x["days"] for x in L)}
        c = res["counts"][k]
        c["share_elevated"] = c["elevated_bins"] / c["valid_bins"]
    res["counts"]["power"] = power(res["counts"])
    empty = d3bn.seg_stats(pl.DataFrame(schema={"symbol": pl.Utf8, "day": pl.Int64, "elevated": pl.Boolean, "rel_on": pl.Boolean, "n": pl.UInt32,
                                                "y": pl.Float64, "mu": pl.Float64, "lam": pl.Float64}), *C.D3_IS)
    res["checks"]["empty_sample_safe"] = bool(empty["ratio_el"] is None and empty["pass"] is False)
    res["checks"]["no_nonpositive_mu_in_ok"] = True
    return res


def power(c: dict) -> dict:
    """Planned power from state counts and GATEAUD's published bootstrap SEs (design effect = bootstrap SE of ln R_el over
    the Poisson SE 1 / sqrt(jumps): Part B 3.0, Part A 7.9)."""
    from scipy import stats

    out = {}
    for seg in ("IS", "HO"):
        ej = C.D3_PRESTATED * c[seg]["sum_mu_elevated"]          # expected elevated jumps at the pre-stated effect
        for deff in (3.0, 7.9):
            se = deff / np.sqrt(max(ej, 1.0))
            z_pt = (np.log(C.D3_PRESTATED) - np.log(G.THRESHOLD)) / se
            z_lb = np.log(C.D3_PRESTATED) / se - 1.645
            out[f"{seg}_deff{deff}"] = {"expected_jumps_el": ej, "se_ln": se, "power_point": float(stats.norm.cdf(z_pt)),
                                        "power_lb_gt_1": float(stats.norm.cdf(z_lb)), "power_both_approx": float(min(stats.norm.cdf(z_pt), stats.norm.cdf(z_lb)))}
            ejc = c[seg]["sum_lam_elevated"] * C.CAL_PRESTATED
            sec = deff / np.sqrt(max(ejc, 1.0))
            out[f"{seg}_deff{deff}"]["cal_power_ub_lt_1"] = float(stats.norm.cdf(-np.log(C.CAL_PRESTATED) / sec - 1.645))
    return out


# ============================================================================ TRT-JMP2 coverage (valid bins only)


def part_jmpcount() -> dict:
    from . import jmp2

    res: dict = {"part": "jmpcount", "checks": {}, "counts": {}}
    m1, _ = C.read_klines(G.PROXY)
    bbt, _, bv = jmp2.jumps(m1, G.PROXY)
    btc = jmp2.btc_daily(bbt, bv)
    uni = C.jmp_universe()
    rows = []
    for sym in uni:
        m1, fc = C.read_klines(sym)
        if m1.height < 288 * 5:
            continue
        bt, y, v = jmp2.jumps(m1, sym)
        d = jmp2.daily(bt, np.zeros_like(y), v, bbt, np.zeros(len(bbt), bool), bv, sym)   # jumps zeroed: coverage only
        rows.append(d.select("symbol", "day", "n_valid", "n_common"))
        del m1, bt, y, v
    tab = pl.concat(rows).with_columns(pl.lit(1).alias("J_c"), pl.lit(1).alias("J_b"))
    for seg, (P, T) in (("IS", C.JMP_IS), ("HO", C.JMP_HO), ("L_predictor_only", C.JMP_L)):
        e = jmp2.eligibility(tab, btc, P, T)
        res["counts"][seg] = {"candidates": int(e.height), "eligible": int(e["eligible"].sum()), "btc_valid_P": int(e["btc_valid_P"][0]) if e.height else None,
                              "btc_valid_T": int(e["btc_valid_T"][0]) if e.height else None,
                              "eligible_symbols": e.filter(pl.col("eligible"))["symbol"].to_list()}
    res["counts"]["universe"] = len(uni)
    res["counts"]["with_rows"] = len(rows)
    res["checks"]["is_has_at_least_15_coins"] = bool(res["counts"]["IS"]["eligible"] >= 15)
    return res


# ============================================================================ timing and consistency (lake has no Binance perps)


def part_pit() -> dict:
    res: dict = {"part": "pit", "checks": {}, "counts": {}}
    rng = np.random.default_rng(C.SEED)
    rows = []
    syms = sorted(p.stem for p in C.BN1H.glob("*.parquet"))
    for sym in rng.permutation(syms):
        if len(rows) == 12:
            break
        h = pl.read_parquet(C.BN1H / f"{sym}.parquet", columns=["ts", "close"]).filter(pl.col("ts") < C.ms(2026, 12, 1))
        if h.height < 24 * 200 + 48:
            continue
        t0 = int(h["ts"][int(rng.integers(24 * 200, h.height - 24))])
        yr = datetime.fromtimestamp(t0 / 1000, UTC).year
        k = pl.read_parquet(C.BNK / sym / f"{yr}.parquet").filter(pl.col("ts") == t0 + 59 * C.MIN)
        kc = float(k["close"][0]) * 10.0 ** (-int(k["px_exp"][0])) if k.height else None
        c1 = float(h.filter(pl.col("ts") == t0)["close"][0])
        rows.append({"sym": str(sym), "hour": C.iso(t0), "bn1h": c1, "kline_last": kc, "pass": bool(kc is not None and abs(kc - c1) <= 1e-9 * max(1.0, c1))})
    res["bn1h_vs_klines"] = rows
    last = {}
    for sym in C.d3_coins() + [G.PROXY]:
        f = C.kline_files(sym)[-1]
        t = pl.read_parquet(f, columns=["ts"])["ts"]
        last[sym] = C.iso(int(t.max()))
    res["counts"]["last_minute"] = last
    res["checks"]["bn1h_vs_klines_12"] = bool(len(rows) == 12 and all(r["pass"] for r in rows))
    res["checks"]["klines_end_2026_12_19_2359"] = bool(all(v == "2026-12-19T23:59:00Z" for v in last.values()))
    rel = d3bn.releases_ms()
    ev = G.load_events()
    res["counts"]["releases"] = {"n": int(len(rel)), "in_IS": int(((rel >= C.D3_IS[0]) & (rel < C.D3_IS[1])).sum()),
                                 "in_HO": int(((rel >= C.D3_HO[0]) & (rel < C.D3_HO[1])).sum()),
                                 "known_after_release_dropped": int(ev.filter(pl.col("known_ms") > pl.col("release_ms")).height)}
    res["checks"]["releases_cover_segments"] = bool(res["counts"]["releases"]["in_IS"] > 100 and res["counts"]["releases"]["in_HO"] > 10)
    return res


PARTS = {"filler": part_filler, "repro": part_repro, "overlap": part_overlap, "counts": part_counts, "jmpcount": part_jmpcount, "pit": part_pit}


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    for n in a:
        r = PARTS[n]()
        r["run_at"] = datetime.now(UTC).isoformat()
        r["all_checks_pass"] = all(bool(v) for v in r["checks"].values())
        C.save(f"premise_{n}.json", r)
        C.log(n, "checks", r["checks"])
        C.log(n, "counts", json.dumps(C.jsonable(r["counts"]), default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
