"""SWEEP premise D-SWEEP-P (charter v3 PS-1 / RB-1): reproductions, counts, mechanics and placebo pilots only. No statistic
on a SWEEP target is computed or printed here: no per-symbol sweep-share correlation, no markout difference of fills in
liquidation-cluster minutes, no odds ratio of a sweep fill after pre-posting extreme candles, no forecast error of a sweep
share, no D3 rate ratio and no Part B saving of a taker list. Pilots use placebo labels (shifted clusters, states or
counts; another symbol's history) and store standard errors only.

Parts (each writes data/research/sweep/premise_part_<name>.json; `all_pass` in premise.json gates every test run):
  a  RB-1 EXECCOST: MEC-AS1-PEGFILL's per-part D (-1.50 / -2.63 bp), bootstrap bands and p, the adverse-candle share
     (33 / 34 %) and the cost per average fill rebuilt from pegx / peg_flags with EXECCOST's own estimator and seeds; equal to
     res.json; source sha256 of the inputs.
  b  The frame: EXECCOST's flags (dec_adv, dec_sup, fill_adv, fill_sup, fill_adv_strict) rebuilt from events_peg_symbols with
     execcost.common.annotate on every peg row (equal to peg_flags), the SWEEP FLAG at f and the pre-posting counts
     (frame.parquet); the sweep flag recomputed by a plain loop on 3 symbol-days (D-SWEEP-RULE's crypto picks); counts.
  c  The IDEATION-12 exact checks: D-SWEEP-RULE (premise confirmed; the touch / queue-safe per-fill ratio that sizes any
     per-fill term) and D-LIQ-COV-PEG (every fill inside LIQCOST's window covered), files sha256-pinned.
  d  LIQCOST: cluster minutes rebuilt with liqgate.data.cluster_minutes on LIQCOST's coverage rule for 3 symbol-days (equal to
     clusters.parquet); counts of fills in cluster minutes, by side, after a cluster, with a print in the fill candle.
  e  XVBASIS: D3 states rebuilt with xvbasis.d3xv.bybit_states for 3 coins over the window (3 coin-days and every row
     compared to d3_states.parquet); counts of decision-sides by state source, exclusions and the elevated share.
  f  Counts for TRT-SWEEP-SHARE, OSA-SWEEP-OWN, MEC-AS1-CLUSTER and MON-SWEEP-TAKE (the Part A rule's switch set).
  g  Placebo pilots (SEs only), power per id and part, IP-1 decisions.
  h  Metric sanity on synthetic extremes.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name sweep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sweep.premise a|b|c|d|e|f|g|h|summary
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.sweep import common as C
from ai_trader.research.sweep import data as DT

TOL = 1e-9
GATES = {"a_execcost": "pass", "b_frame": "pass", "c_dchecks": "pass", "d_liq": "pass", "e_d3": "pass", "h_sanity": "pass"}
LIQ_CHECK_DAYS = ("2026-11-21", "2026-12-09", "2026-12-16")
D3_CHECK = (("BTC", "2026-11-25"), ("SOL", "2026-12-10"), ("ZEC", "2026-12-20"))


def _close(a, b, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


def _part(name: str, obj: dict) -> dict:
    C.save(f"premise_part_{name}.json", obj)
    return obj


def _parts() -> dict:
    out = {}
    for f in sorted(C.OUT.glob("premise_part_*.json")):
        out[f.stem[len("premise_part_"):]] = json.loads(f.read_text(encoding="utf-8"))
    return out


# ============================================================================ a: EXECCOST reproduction
def a_execcost() -> dict:
    from ai_trader.research.execcost import common as EC
    from ai_trader.research.execcost import run as ER

    pub = json.loads((C.EX / "res.json").read_text(encoding="utf-8"))["MEC-AS1-PEGFILL"]
    F = ER.peg_frame()
    cr = F.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0) & pl.col("filled"))
    got = ER._parts_lower(cr, "mark60", "fill_adv", "sd", EC.SEED)
    checks = {}
    for p in ("A", "B"):
        g, q = got[p], pub["primary"][p]
        ks = ("mean", "lb95", "ub95", "p_ge_h0", "p_le_mat", "p_ge_h0_analytic", "se_cr1", "G")
        checks[f"PEGFILL D part {p}"] = {"got": {k: g.get(k) for k in ks}, "published": {k: q.get(k) for k in ks},
                                         "pass": all(_close(g.get(k), q.get(k)) for k in ks)}
        cnt = ("n_flag", "n_other", "symbol_days")
        checks[f"PEGFILL counts part {p}"] = {"got": {k: g.get(k) for k in cnt}, "published": {k: q.get(k) for k in cnt}, "pass": all(g.get(k) == q.get(k) for k in cnt)}
        m = cr.filter((pl.col("part") == p) & pl.col("mark60").is_finite())
        sh = float(m["fill_adv"].mean())
        checks[f"adverse-candle share part {p}"] = {"got": sh, "published": pub["share_fill_adv"][p], "pass": _close(sh, pub["share_fill_adv"][p])}
        checks[f"cost per average fill part {p}"] = {"got": sh * g["mean"], "published": pub["cost_per_average_fill_bp"][p],
                                                     "pass": _close(sh * g["mean"], pub["cost_per_average_fill_bp"][p])}
    src = {n: C.sha256_file(C.EX / n) for n in ("peg_flags.parquet", "pegx.parquet", "events_peg_symbols.parquet", "res.json")}
    src |= {"liqcost/clusters.parquet": C.sha256_file(C.LQ / "clusters.parquet"), "liqcost/liq_prints.parquet": C.sha256_file(C.LQ / "liq_prints.parquet"),
            "xvbasis/d3_states.parquet": C.sha256_file(DT.XVB_STATES)}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values()), "sources_sha256": src,
           "rows": {"peg_rows": F.height, "crypto_tiered_fills": cr.height}}
    return _part("a_execcost", out)


# ============================================================================ b: frame and the sweep flag
def b_frame() -> dict:
    Fr, meta = DT.build_frame()
    Fr.write_parquet(C.guard(C.OUT / DT.FRAME), compression="zstd")
    checks = {"EXECCOST flags rebuilt equal on every peg row": {"mismatch_symbols": meta["flag_mismatch_symbols"], "rows": meta["rows"],
                                                                "pass": not meta["flag_mismatch_symbols"]}}
    F = DT.base_frame()
    bad_sub = int(F.filter(pl.col("sw") & ~pl.col("fill_adv")).height)
    bad_unf = int(F.filter(pl.col("sw") & ~pl.col("filled")).height)
    checks["sweep flag implies fill_adv and filled"] = {"sw_not_fill_adv": bad_sub, "sw_not_filled": bad_unf, "pass": bad_sub == 0 and bad_unf == 0}
    checks["frame joins every peg row once"] = {"frame_rows": Fr.height, "joined": F.height, "pass": Fr.height == meta["rows"] == F.height}
    # plain-loop recompute of the sweep flag and k_adv on D-SWEEP-RULE's three crypto picks of 2026-12-09
    picks = [p for p in json.loads((C.I12 / "D-SWEEP-RULE.json").read_text(encoding="utf-8"))["picks"] if p["klass"] != "tradfi_stock_etf"][:3]
    EV = DT.events_by_symbol([p["symbol"] for p in picks])
    loop = []
    for pk in picks:
        g = F.filter((pl.col("symbol") == pk["symbol"]) & (pl.col("day") == pk["dnum"]))
        eg, es = EV[pk["symbol"]]
        sign_at = dict(zip(eg.tolist(), es.tolist(), strict=True))
        sw_l, k_l = [], []
        for i, side, f in zip(g["i"].to_list(), g["side"].to_list(), g["f"].to_list(), strict=True):
            sw_l.append(bool(f >= 0 and sign_at.get(f, 0) == -side))
            k_l.append(sum(1 for c in range(i - C.PRE_LO, i - C.PRE_HI + 1) if sign_at.get(c, 0) == -side))
        ok = sw_l == g["sw"].to_list() and k_l == g["k_adv"].to_list()
        loop.append({**pk, "rows": g.height, "sweep_fills": int(sum(sw_l)), "pass": bool(ok and g.height > 0)})
    checks["sweep flag and k_adv by a plain loop on 3 symbol-days"] = {"picks": loop, "pass": all(x["pass"] for x in loop)}
    cr = DT.crypto(F)
    counts = {}
    for p in ("A", "B"):
        for k, name in enumerate(C.TIER_NAMES):
            g = cr.filter((pl.col("part") == p) & (pl.col("tier") == k))
            fl = g.filter(pl.col("filled"))
            lo, hi = C.wilson(int(fl["sw"].sum()), fl.height)
            counts[f"{name} {p}"] = {"decision_sides": g.height, "fills": fl.height, "sweep_fills": int(fl["sw"].sum()),
                                     "sweep_share_of_fills": float(fl["sw"].mean()) if fl.height else None, "wilson95": [lo, hi],
                                     "fill_adv_share": float(fl["fill_adv"].mean()) if fl.height else None,
                                     "symbols": int(g["symbol"].n_unique())}
    tf = DT.tradfi_se(F).filter(pl.col("filled"))
    for p in ("A", "B"):
        g = tf.filter(pl.col("part") == p)
        counts[f"tradfi_stock_etf {p}"] = {"fills": g.height, "sweep_fills": int(g["sw"].sum()), "sweep_share_of_fills": float(g["sw"].mean()) if g.height else None}
    pooled = {p: float(cr.filter(pl.col("filled") & (pl.col("part") == p))["sw"].mean()) for p in ("A", "B")}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values()), "counts_by_tier_part": counts, "pooled_sweep_share_crypto": pooled,
           "sweep_share_of_fill_adv": {p: float(cr.filter(pl.col("fill_adv") & (pl.col("part") == p))["sw"].mean()) for p in ("A", "B")},
           "frame_sha256": C.sha256_file(C.OUT / DT.FRAME)}
    return _part("b_frame", out)


# ============================================================================ c: IDEATION-12 exact checks
def c_dchecks() -> dict:
    sr = json.loads((C.I12 / "D-SWEEP-RULE.json").read_text(encoding="utf-8"))
    lc = json.loads((C.I12 / "D-LIQ-COV-PEG.json").read_text(encoding="utf-8"))
    q, t = sr["rules"]["queue"]["pooled"], sr["rules"]["touch"]["pooled"]
    scale = t["per_fill_cost_bp"] / q["per_fill_cost_bp"]
    checks = {"D-SWEEP-RULE reproduced peg_flags / pegx and confirmed": {"result": sr["result"], "premise": sr["premise"],
                                                                          "reproduction_ok": all(r.get("ok") for r in sr["reproduction"]),
                                                                          "pass": sr["result"] == "descriptive" and sr["premise"] == "confirmed"},
              "D-LIQ-COV-PEG confirmed (fills inside the window covered)": {"premise": lc["premise"], "covered_share_by_part": {p: v["covered_share"] for p, v in lc["by_part"].items()},
                                                                          "pass": lc["premise"] == "confirmed" and all((v["covered_share"] or 0) >= 0.999 for v in lc["by_part"].values())}}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values()),
           "touch_scale": {"queue_per_fill_bp": q["per_fill_cost_bp"], "touch_per_fill_bp": t["per_fill_cost_bp"], "ratio": scale,
                           "queue_minus_touch_bp": q["per_fill_cost_bp"] - t["per_fill_cost_bp"],
                           "note": "D-SWEEP-RULE's pooled per-average-fill cost of the 30 s adverse-candle window on 9 symbol-days; any per-fill term is sized on the touch number (ratio x queue-safe)"},
           "sha256": {"D-SWEEP-RULE.json": C.sha256_file(C.I12 / "D-SWEEP-RULE.json"), "D-LIQ-COV-PEG.json": C.sha256_file(C.I12 / "D-LIQ-COV-PEG.json")}}
    return _part("c_dchecks", out)


# ============================================================================ d: LIQCOST clusters
def d_liq() -> dict:
    from ai_trader.research.liqcost import common as LC
    from ai_trader.research.liqcost import data as LD
    from ai_trader.research.liqgate.data import cluster_minutes

    cl = DT.clusters()
    liq = LD.liq_prints()
    hours = LD.covered_hours(liq)
    hs = np.array(sorted(set(int(h) for h in hours)), np.int64)
    t0, t1 = LC.LIQ_START // C.MIN, LC.AS_OF // C.MIN
    F = DT.base_frame()
    cr = DT.crypto(F)
    peg_syms = set(cr["symbol"].unique().to_list())
    checks, picks = {}, []
    for dstr in LIQ_CHECK_DAYS:
        d0 = C.ms(datetime.fromisoformat(dstr).replace(tzinfo=UTC)) // C.MIN
        c = (cl.filter((pl.col("minute") >= d0) & (pl.col("minute") < d0 + 1440) & pl.col("symbol").is_in(list(peg_syms)))
             .group_by("symbol").len().sort(["len", "symbol"], descending=[True, False]))
        sym = c["symbol"][0]
        fm = (pl.scan_parquet(LC.LIQGATE / "flow1m_slim.parquet").filter((pl.col("symbol") == sym) & pl.col("close").is_not_null() & (pl.col("close") > 0)
                                                                        & (pl.col("minute") >= t0) & (pl.col("minute") < t1)).select("minute").collect()["minute"].to_numpy().astype(np.int64))
        cov = np.sort(fm[np.isin(fm * C.MIN // C.H1 * C.H1, hs)])
        got = cluster_minutes(sym, liq.filter(pl.col("symbol") == sym), cov, t0, t1)
        got_d = got[(got >= d0) & (got < d0 + 1440)]
        pub = np.sort(cl.filter((pl.col("symbol") == sym) & (pl.col("minute") >= d0) & (pl.col("minute") < d0 + 1440))["minute"].to_numpy().astype(np.int64))
        pub_all = np.sort(cl.filter(pl.col("symbol") == sym)["minute"].to_numpy().astype(np.int64))
        picks.append({"day": dstr, "symbol": sym, "cluster_minutes_day": int(len(pub)), "rebuilt_day": int(len(got_d)), "equal_day": bool(np.array_equal(got_d, pub)),
                      "equal_whole_window": bool(np.array_equal(np.sort(got), pub_all)), "pass": bool(np.array_equal(got_d, pub) and len(pub) > 0)})
    checks["cluster minutes rebuilt on 3 symbol-days"] = {"picks": picks, "pass": all(p["pass"] for p in picks)}
    L = DT.liq_labels(F, cl)
    Pi = DT.print_in_candle(F)
    G = F.join(L, on=["symbol", "i", "side"], how="inner").join(Pi, on=["symbol", "i", "side"], how="left")
    counts = {}
    for name, q in (("crypto", DT.crypto(G)), ("tradfi_stock_etf", DT.tradfi_se(G))):
        for p in ("A", "B"):
            g = q.filter((pl.col("part") == p) & pl.col("mark60").is_finite())
            both = g.group_by("sd").agg(pl.col("liq").any().alias("a"), (~pl.col("liq")).any().alias("o")).filter(pl.col("a") & pl.col("o")).height
            counts[f"{name} {p}"] = {"fills_in_window": g.height, "fills_in_cluster_minute": int(g["liq"].sum()), "share": float(g["liq"].mean()) if g.height else None,
                                     "symbol_days_with_both": both, "adverse_side": int((g["liq_side"] == "adverse").sum()), "same_side": int((g["liq_side"] == "same").sum()),
                                     "after60_not_in": int(g["after60"].sum()), "sweep_fills": int(g["sw"].sum()),
                                     "sweep_fills_with_print_in_candle": int((g["sw"] & g["print_in"].fill_null(False)).sum()),
                                     "symbols_with_cluster_fill": int(g.filter(pl.col("liq"))["symbol"].n_unique())}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values()), "counts": counts, "clusters_total": cl.height,
           "outside_window_fills": int(DT.crypto(F).filter(pl.col("filled") & ((pl.col("fmin") < C.ms(C.LIQ_START) // C.MIN) | (pl.col("fmin") >= C.ms(C.LIQ_END) // C.MIN))).height)}
    return _part("d_liq", out)


# ============================================================================ e: D3 states
def e_d3() -> dict:
    from ai_trader.research.xvbasis import d3xv

    coins = tuple(c for c, _ in D3_CHECK)
    st, meta = d3xv.bybit_states(C.ms(C.D3_START), C.ms(C.D3_END), coins=coins)
    pub = pl.read_parquet(DT.XVB_STATES).filter(pl.col("coin").is_in(list(coins)))
    checks, cd = {}, []
    cols = ["ratio", "elevated", "state_ok", "proxy_on"]
    for coin, dstr in D3_CHECK:
        d0 = C.ms(datetime.fromisoformat(dstr).replace(tzinfo=UTC)) // C.MIN
        a = st.filter((pl.col("coin") == coin) & (pl.col("minute") >= d0) & (pl.col("minute") < d0 + 1440)).sort("minute")
        b = pub.filter((pl.col("coin") == coin) & (pl.col("minute") >= d0) & (pl.col("minute") < d0 + 1440)).sort("minute")
        j = a.join(b, on="minute", how="full", suffix="_p")
        same = a.height == b.height == j.height and all(
            ((j[c] == j[f"{c}_p"]) | (j[c].is_null() & j[f"{c}_p"].is_null())).fill_null(False).all() if c != "ratio"
            else bool(np.allclose(j[c].to_numpy().astype(float), j[f"{c}_p"].to_numpy().astype(float), atol=1e-9, equal_nan=True)) for c in cols)
        cd.append({"coin": coin, "day": dstr, "rows": a.height, "elevated_minutes": int(a["elevated"].sum()), "pass": bool(same and a.height > 0)})
    whole = st.sort(["coin", "minute"]).join(pub.sort(["coin", "minute"]), on=["coin", "minute"], how="full", suffix="_p")
    eq_whole = bool(st.height == pub.height == whole.height and (whole["elevated"] == whole["elevated_p"]).fill_null(False).all())
    checks["D3 states rebuilt on 3 coin-days (bybit_states)"] = {"coin_days": cd, "whole_window_3_coins_elevated_equal": eq_whole, "pass": all(x["pass"] for x in cd)}
    F = DT.base_frame()
    cr = DT.crypto(F)
    D, cnt = DT.d3_labels(cr)
    G = DT.d3_part(cr.join(D, on=["symbol", "i", "side"], how="inner"))
    counts = {"labelling": cnt, "split": "MEC-SWEEP-D3 parts: A before 2026-12-15, B from 2026-12-15 (H-AS1's Part A holds 3 D3-valid peg days)"}
    for p in ("A", "B"):
        g = G.filter((pl.col("part") == p) & pl.col("d3_ok"))
        counts[p] = {"decision_sides": g.height, "elevated": int(g["el"].sum()), "elevated_share": float(g["el"].mean()) if g.height else None,
                     "symbols": int(g["symbol"].n_unique()), "days": int(g["day"].n_unique()),
                     "own_coin_rows": int((g["d3_src"] == "own").sum()), "fallback_rows": int((g["d3_src"] == "fallback").sum()),
                     "symbols_with_both_states": int(g.group_by("symbol").agg(pl.col("el").any().alias("a"), (~pl.col("el")).any().alias("o")).filter(pl.col("a") & pl.col("o")).height),
                     "days_with_elevated": int(g.filter(pl.col("el"))["day"].n_unique())}
    out = {"checks": checks, "pass": all(v["pass"] for v in checks.values()), "counts": counts, "meta": {k: meta[k] for k in ("cache_minutes", "proxy_on_share", "pool_symbols", "fallback_symbols")}}
    return _part("e_d3", out)


# ============================================================================ f: counts for TRT / OSA / CLUSTER / TAKE
def f_counts() -> dict:
    F = DT.base_frame()
    cr = DT.crypto(F)
    fl = cr.filter(pl.col("filled"))
    per = fl.group_by("symbol", "part").agg(pl.len().alias("n"))
    wide = per.pivot(on="part", index="symbol", values="n").fill_null(0)
    trt = {"symbols_any": wide.height, "eligible_min30_both_parts": int(((wide["A"] >= C.MIN_FILLS) & (wide["B"] >= C.MIN_FILLS)).sum()),
           "eligible_min100_both_parts": int(((wide["A"] >= 100) & (wide["B"] >= 100)).sum()), "days": {p: int(fl.filter(pl.col("part") == p)["day"].n_unique()) for p in ("A", "B")}}
    sd = fl.group_by("symbol", "day", "part").agg(pl.len().alias("n"))
    osa = {}
    for p in ("A", "B"):
        g = sd.filter(pl.col("part") == p).sort("symbol", "day")
        lo = int(g["day"].min())
        el = 0
        for (s,), h in g.group_by(["symbol"]):
            h = h.sort("day")
            _, nn = C.trailing_share(h["day"].to_numpy(), np.zeros(h.height), h["n"].to_numpy(), C.TRAIL, lo)
            el += int(((h["n"].to_numpy() >= C.MIN_DAY_FILLS) & (nn >= C.MIN_TRAIL_FILLS)).sum())
        osa[p] = {"symbol_days": g.height, "target_days_min10": int((g["n"] >= C.MIN_DAY_FILLS).sum()), "eligible_with_trailing": el}
    clu = {}
    for p in ("A", "B"):
        g = cr.filter(pl.col("part") == p)
        clu[p] = {"decision_sides": g.height, "k0": int((g["k_adv"] == 0).sum()), "k1": int((g["k_adv"] == 1).sum()), "k2plus": int((g["k_adv"] >= 2).sum()),
                  "symbol_days": int(g["sd"].n_unique()),
                  "strata_with_both_k0_k2": int(g.group_by("sd").agg((pl.col("k_adv") == 0).any().alias("a"), (pl.col("k_adv") >= 2).any().alias("b")).filter(pl.col("a") & pl.col("b")).height),
                  "sweep_fills": int(g["sw"].sum())}
    J = DT.take_frame(F)
    take = {}
    for name, q in (("crypto", DT.crypto(J)), ("tradfi_stock_etf", DT.tradfi_se(J))):
        rule = DT.take_rule(q, "A")
        sw = rule.filter(pl.col("switch"))
        nB = q.filter((pl.col("part") == "B") & pl.col("symbol").is_in(sw["symbol"].to_list()))
        take[name] = {"joined_rows": {p: int(q.filter(pl.col("part") == p).height) for p in ("A", "B")}, "rule_symbols": rule.height,
                      "switch_symbols": sw["symbol"].to_list(), "n_switch": sw.height, "partB_decisions_on_switched": nB.height,
                      "partB_symbol_days_on_switched": int(nB["sd"].n_unique()) if nB.height else 0,
                      "partA_mean_saving_of_switched": [float(x) for x in sw["mean_saving"].to_list()]}
    # flag arm: Part A sweep share >= tier share + 10 points
    shA = fl.filter(pl.col("part") == "A").group_by("symbol").agg(pl.col("sw").mean().alias("sh"), pl.len().alias("n"), pl.col("tier").mode().first().alias("tier"))
    tierA = fl.filter(pl.col("part") == "A").group_by("tier").agg(pl.col("sw").mean().alias("tsh"))
    fs = shA.join(tierA, on="tier").filter((pl.col("n") >= C.MIN_FILLS) & (pl.col("sh") >= pl.col("tsh") + C.FLAG_SPREAD))
    take["flag_arm_symbols"] = fs["symbol"].sort().to_list()
    out = {"TRT-SWEEP-SHARE": trt, "OSA-SWEEP-OWN": osa, "MEC-AS1-CLUSTER": clu, "MON-SWEEP-TAKE": take, "pass": True,
           "note": "counts and the Part A rule only; no Part B saving, share correlation or odds ratio is computed"}
    return _part("f_counts", out)


# ============================================================================ g: placebo pilots, power, IP-1
def g_pilots() -> dict:
    F = DT.base_frame()
    cr = DT.crypto(F)
    pil, pw = {}, {}
    # MEC-SWEEP-LIQ: clusters shifted by +1 day (placebo); SE of the symbol-day FE difference only
    cl = DT.clusters()
    Lp = DT.liq_labels(F, cl, shift_min=1440)
    G = DT.crypto(F.join(Lp, on=["symbol", "i", "side"], how="inner"))
    pil["MEC-SWEEP-LIQ"] = {}
    for p in ("A", "B"):
        g = G.filter((pl.col("part") == p) & pl.col("mark60").is_finite())
        s, h, na, no = C.within_parts(g["mark60"].to_numpy(), g["liq"].to_numpy(), g["sd"].to_numpy())
        r = C.test_lower(s, h, C.H0_LIQ, C.MAT_LIQ, seed=C.SEED + 900)
        pil["MEC-SWEEP-LIQ"][p] = {"placebo_flag_fills": int(na.sum()), "symbol_days": len(h), "se_cr1": r.get("se_cr1"), "boot_sd": r.get("boot_sd")}
    pw["MEC-SWEEP-LIQ"] = {f"D={e}": {p: C.power_z(e, pil["MEC-SWEEP-LIQ"][p]["se_cr1"], C.H0_LIQ, C.MAT_LIQ, up=False) for p in ("A", "B")} for e in (-1.0, -1.5, -2.0)}
    # MEC-AS1-CLUSTER: k_adv from 24 h earlier (placebo); SE of ln MH OR only
    pil["MEC-AS1-CLUSTER"] = {}
    for p in ("A", "B"):
        g = cr.filter((pl.col("part") == p) & ((pl.col("k_adv_pl") == 0) | (pl.col("k_adv_pl") >= 2)))
        t = g.group_by("sd").agg((pl.col("sw") & (pl.col("k_adv_pl") >= 2)).sum().alias("a"), ((~pl.col("sw")) & (pl.col("k_adv_pl") >= 2)).sum().alias("b"),
                                 (pl.col("sw") & (pl.col("k_adv_pl") == 0)).sum().alias("c"), ((~pl.col("sw")) & (pl.col("k_adv_pl") == 0)).sum().alias("d"))
        m = C.mh_or(t["a"], t["b"], t["c"], t["d"])
        dr = C.boot_or_strata(t["a"], t["b"], t["c"], t["d"], seed=C.SEED + 910)
        dl = np.log(dr[np.isfinite(dr) & (dr > 0)])
        pil["MEC-AS1-CLUSTER"][p] = {"strata": m["strata"], "se_ln_rgb": m["se_ln"], "boot_sd_ln": float(np.std(dl, ddof=1)) if len(dl) > 1 else None}
    pw["MEC-AS1-CLUSTER"] = {}
    for e in (1.3, 1.5, 2.0):
        pw["MEC-AS1-CLUSTER"][f"OR={e}"] = {p: C.power_z(math.log(e), pil["MEC-AS1-CLUSTER"][p]["boot_sd_ln"], math.log(C.H0_OR), math.log(C.MAT_OR)) for p in ("A", "B")}
    # MEC-SWEEP-D3: states shifted by +1 day (placebo); SE of ln RR (day bootstrap) only
    D, _ = DT.d3_labels(cr, shift_min=1440)
    G = DT.d3_part(cr.join(D, on=["symbol", "i", "side"], how="inner").filter(pl.col("d3_ok")))
    pil["MEC-SWEEP-D3"] = {}
    for p in ("A", "B"):
        g = G.filter(pl.col("part") == p)
        A_, N1, Cc, N0 = _rr_mats(g, "el")
        dr = C.boot_rr_daymatrix(A_, N1, Cc, N0, seed=C.SEED + 920)
        dl = np.log(dr[np.isfinite(dr) & (dr > 0)])
        pil["MEC-SWEEP-D3"][p] = {"decision_sides": g.height, "placebo_elevated_share": float(g["el"].mean()) if g.height else None,
                                  "days": int(g["day"].n_unique()), "boot_sd_ln_day": float(np.std(dl, ddof=1)) if len(dl) > 1 else None}
    pw["MEC-SWEEP-D3"] = {f"RR={e}": {p: C.power_z(math.log(e), pil["MEC-SWEEP-D3"][p]["boot_sd_ln_day"], math.log(C.H0_RR), math.log(C.MAT_RR)) for p in ("A", "B")}
                          for e in (1.3, 1.5, 2.0)}
    # OSA-SWEEP-OWN: placebo forecaster = another symbol's trailing share (random permutation within tier-day); SE of the ratio only
    pil["OSA-SWEEP-OWN"] = {}
    from ai_trader.research.sweep import run as R

    for p in ("A", "B"):
        T = R.osa_table(cr, p, C.TRAIL)
        rng = np.random.default_rng(C.SEED + 930)
        T = T.with_columns(pl.Series("u", rng.random(T.height))).sort(["day", "tier", "u"])
        own = T["own"].to_numpy().copy()
        grp = (T["day"].cast(pl.Utf8) + "|" + T["tier"].cast(pl.Utf8)).to_numpy()
        pl_own = own.copy()
        for gk in np.unique(grp):
            j = np.flatnonzero(grp == gk)
            if len(j) > 1:
                pl_own[j] = np.roll(own[j], 1)
        y = T["y"].to_numpy()
        r_, dr, info = C.mae_ratio_days(y - pl_own, y - T["tier_ref"].to_numpy(), T["day"].to_numpy(), seed=C.SEED + 931)
        pil["OSA-SWEEP-OWN"][p] = {"eligible_symbol_days": T.height, "days": info["days"], "boot_sd_ratio_placebo": float(np.nanstd(dr, ddof=1)), "se_delta_placebo": info["se_delta"]}
    pw["OSA-SWEEP-OWN"] = {f"ratio={e}": {p: C.power_z(e, pil["OSA-SWEEP-OWN"][p]["boot_sd_ratio_placebo"], C.H0_MAE, C.MAT_MAE, up=False) for p in ("A", "B")} for e in (0.6, 0.7, 0.8)}
    # TRT-SWEEP-SHARE: Fisher power at the unit count (both arms of the primary)
    fc = _parts().get("f_counts", {})
    n = fc.get("TRT-SWEEP-SHARE", {}).get("eligible_min30_both_parts", 0)
    pw["TRT-SWEEP-SHARE"] = {f"rho={r}": C.power_trait(r, n) for r in (0.5, 0.6, 0.7)} | {
        f"partial={r}": C.power_trait(r, n, bar_hi=C.PARTIAL_BAR, bar_lo=0.0, k=3) for r in (0.3, 0.4, 0.5)} | {"n_units": n}
    # MON-SWEEP-TAKE: SE of the Part B per-decision saving from Part A's switched-symbol decisions (SE only; Part A is the rule's sample)
    tk = fc.get("MON-SWEEP-TAKE", {}).get("crypto", {})
    if tk.get("n_switch"):
        J = DT.crypto(DT.take_frame(F))
        g = J.filter((pl.col("part") == "A") & pl.col("symbol").is_in(tk["switch_symbols"]))
        sdd = g.group_by("sd").agg(pl.col("saving").sum().alias("s"), pl.len().alias("n"))
        from ai_trader.research.microrep.common import cr1_ratio

        se_a = cr1_ratio(sdd["s"].to_numpy(), sdd["n"].to_numpy())["se"]
        scale = math.sqrt(max(sdd.height, 1) / max(tk.get("partB_symbol_days_on_switched", 1), 1))
        pil["MON-SWEEP-TAKE"] = {"partA_se_cr1": se_a, "projected_partB_se": se_a * scale if se_a else None}
        pw["MON-SWEEP-TAKE"] = {f"saving={e}": C.power_z(e, pil["MON-SWEEP-TAKE"]["projected_partB_se"], C.H0_TAKE, C.MAT_TAKE) for e in (0.2, 0.5, 1.0)}
    else:
        pil["MON-SWEEP-TAKE"] = {"note": "no crypto symbol switches under the Part A rule: the id is closed, not tested"}
        pw["MON-SWEEP-TAKE"] = None
    # IP-1: a later read iff the id's joint power at its stated effect is below 0.5
    stated = {"MEC-SWEEP-LIQ": ("D=-1.5", None), "MEC-AS1-CLUSTER": ("OR=2.0", None), "MEC-SWEEP-D3": ("RR=1.5", None), "OSA-SWEEP-OWN": ("ratio=0.7", None)}
    ip1 = {"rule": ("a later read is registered iff the joint (Part A x Part B) power at the stated effect is below 0.5. Stated effects (the ideation's "
                    "expected sizes, above each material bar, where power is 0.5 by construction): LIQ D = -1.5 bp (EXECCOST's sweep penalty scale), "
                    "CLUSTER OR = 2.0 (the ideation's 0.33 -> 0.5 sweep rate), D3 RR = 1.5, OSA ratio = 0.7; TRT-SWEEP-SHARE: Fisher power of rho at 0.6 "
                    "times the partial at 0.4 (one statistic over both parts); MON-SWEEP-TAKE: Part B only, at 0.5 bp"),
           "joint": {}}
    for h, (k, _) in stated.items():
        a, b = pw[h][k]["A"], pw[h][k]["B"]
        ip1["joint"][h] = {"at": k, "A": a, "B": b, "joint": (a * b) if (a is not None and b is not None and np.isfinite(a) and np.isfinite(b)) else None}
    ip1["joint"]["TRT-SWEEP-SHARE"] = {"at": "rho=0.6 & partial=0.4", "joint": pw["TRT-SWEEP-SHARE"]["rho=0.6"] * pw["TRT-SWEEP-SHARE"]["partial=0.4"]}
    if pw["MON-SWEEP-TAKE"]:
        ip1["joint"]["MON-SWEEP-TAKE"] = {"at": "saving=0.5", "joint": pw["MON-SWEEP-TAKE"]["saving=0.5"]}
    ip1["later_read_needed"] = sorted(h for h, v in ip1["joint"].items() if v.get("joint") is None or v["joint"] < 0.5)
    tk = fc.get("MON-SWEEP-TAKE", {}).get("crypto", {})
    gate_take = bool(tk.get("n_switch", 0) >= C.TAKE_MIN_SWITCH and pw.get("MON-SWEEP-TAKE") and pw["MON-SWEEP-TAKE"]["saving=0.5"] >= C.TAKE_MIN_POWER)
    ip1["MON-SWEEP-TAKE_run_gate"] = {"rule": f"run iff the Part A switch set has >= {C.TAKE_MIN_SWITCH} symbols and the Part B power at 0.5 bp >= {C.TAKE_MIN_POWER}; else closed, not tested (run: false), no later read",
                                      "n_switch": tk.get("n_switch"), "power_0p5": (pw.get("MON-SWEEP-TAKE") or {}).get("saving=0.5"), "run": gate_take}
    if not gate_take:
        ip1["later_read_needed"] = [h for h in ip1["later_read_needed"] if h != "MON-SWEEP-TAKE"]
    out = {"pilots": pil, "power": pw, "ip1": ip1, "pass": True, "note": "placebo labels; standard errors only (no placebo or target mean is reported)"}
    return _part("g_pilots", out)


def _rr_mats(g: pl.DataFrame, flag: str):
    """U x D cell matrices (exposed cases, exposed n, unexposed cases, unexposed n) per symbol and UTC day."""
    us = sorted(g["symbol"].unique().to_list())
    ds = sorted(g["day"].unique().to_list())
    ui, di = {u: k for k, u in enumerate(us)}, {d: k for k, d in enumerate(ds)}
    c = g.group_by("symbol", "day").agg((pl.col("sw") & pl.col(flag)).sum().alias("a"), pl.col(flag).sum().alias("n1"),
                                        (pl.col("sw") & ~pl.col(flag)).sum().alias("c"), (~pl.col(flag)).sum().alias("n0"))
    r = np.array([ui[u] for u in c["symbol"].to_list()], np.int64)
    k = np.array([di[d] for d in c["day"].to_list()], np.int64)
    out = []
    for col in ("a", "n1", "c", "n0"):
        M = np.zeros((len(us), len(ds)))
        np.add.at(M, (r, k), c[col].to_numpy().astype(float))
        out.append(M)
    return tuple(out)


# ============================================================================ h: synthetic extremes
def h_sanity() -> dict:
    ch = {}
    # sweep flag: only the fill candle counts, side sign respected, unfilled never swept
    eg, es = np.array([5, 10, 20], np.int64), np.array([-1, 1, -1], np.int8)
    sw = C.sweep_flag(eg, es, np.array([1, -1, 1, 1, -1]), np.array([5, 10, 10, -1, 20]))
    ch["sweep flag on synthetic events"] = {"got": sw.tolist(), "pass": sw.tolist() == [True, True, False, False, False]}
    k = C.count_side(eg, es, np.array([1, -1]), np.array([21, 21]), 100, 1, True)
    ch["pre-posting count"] = {"got": k.tolist(), "pass": k.tolist() == [2, 1]}
    # trait on identical / reversed shares; empty sample
    x = np.linspace(0.1, 0.5, 40)
    ch["spearman identical / reversed"] = {"pass": abs(C.spearman(x, x) - 1) < 1e-12 and abs(C.spearman(x, x[::-1]) + 1) < 1e-12}
    ch["spearman too few"] = {"pass": np.isnan(C.spearman(x[:3], x[:3]))}
    # MH OR: no exposed cases -> None; equal tables -> 1
    ch["MH OR degenerate"] = {"pass": C.mh_or([0, 0], [5, 5], [3, 3], [5, 5])["or"] is None and abs(C.mh_or([2, 2], [8, 8], [2, 2], [8, 8])["or"] - 1) < 1e-12}
    ch["conditional logit = 1 on balanced strata"] = {"pass": abs(C.cl_or([2, 2], [10, 10], [10, 10], [4, 4])["or"] - 1) < 1e-8}
    # MH RR with an empty exposed group -> NaN
    ch["MH RR empty exposed"] = {"pass": np.isnan(C.mh_rr_cells([0], [0], [3], [10]))}
    # MAE ratio: perfect own forecast -> 0; zero reference error -> NaN
    r0, _, _ = C.mae_ratio_days(np.zeros(10), np.ones(10), np.repeat([1, 2], 5), reps=50)
    r1, _, _ = C.mae_ratio_days(np.ones(10), np.zeros(10), np.repeat([1, 2], 5), reps=50)
    ch["MAE ratio extremes"] = {"pass": r0 == 0.0 and np.isnan(r1)}
    # trailing share never uses the target day or another part
    sh, nn = C.trailing_share(np.array([10, 11, 12, 13]), np.array([1, 2, 3, 4]), np.array([10, 10, 10, 10]), 3, 11)
    ch["trailing share window"] = {"got": [None if np.isnan(v) else float(v) for v in sh], "pass": np.isnan(sh[0]) and np.isnan(sh[1]) and abs(sh[2] - 0.2) < 1e-12 and abs(sh[3] - 0.25) < 1e-12}
    # draw_test empty draws
    ch["draw test empty"] = {"pass": C.draw_test(1.2, [], 1.1, 1.5, True)["pass"] is False}
    return _part("h_sanity", {"checks": ch, "pass": all(v["pass"] for v in ch.values())})


def summary() -> dict:
    P = _parts()
    gates = {k: bool(P.get(k, {}).get(v)) for k, v in GATES.items()}
    missing = [k for k in GATES if k not in P]
    out = {"version": C.VERSION, "made": datetime.now(UTC).isoformat(timespec="seconds"), "gates": gates, "missing": missing,
           "all_pass": bool(all(gates.values()) and not missing and "f_counts" in P and "g_pilots" in P)} | P
    C.save("premise.json", out)
    return out


if __name__ == "__main__":
    step = sys.argv[1]
    fn = {"a": a_execcost, "b": b_frame, "c": c_dchecks, "d": d_liq, "e": e_d3, "f": f_counts, "g": g_pilots, "h": h_sanity, "summary": summary}[step]
    r = fn()
    print(json.dumps(C.jsonable({k: v for k, v in r.items() if k not in ("sources_sha256",)}), indent=1)[:12000])
