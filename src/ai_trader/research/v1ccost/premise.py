"""V1CCOST premise step D-V1CCOST-P (charter v3 PS-1), with the exact check D-ER-FUNDSIGN folded in (it is not a separate
exact-check id). Counts and mechanics only: no funding amount is computed on the 4,941 test trades and no trend-side
funding statistic on the broad panel.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v1ccost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ccost.premise

(a) comparators reproduced from the live code: risk.yaml costs, PRIOR_NET_R and the live minimum; trend_sleeves.net_r on
    3 trades (and all 4,941) equal to PKTAUD's frozen r_engine on the er_trades rows; the live walk re-run on 3 symbols
    reproduces their er_trades rows; where the stream R, the paper R and the E[R] prior are computed and that none has a
    funding term.
(b) D-ER-FUNDSIGN: the ingestion passes Bybit's fundingRate unchanged; rate against the last-index premium on the lake's
    index symbols (positive premium -> positive rate means longs pay); trend_sleeves' side convention; H-WS10-4's
    0.037 R rebuilt on its own trades.
(c) mechanics and counts: settlement times and intervals, settlements per trade window, price sources, the stop-exit
    window rule, segment and week counts; the broad panel's eligible coins per segment.
(d) metric sanity on synthetic extremes. (e) pilot SEs and power.
Writes data/research/v1ccost/premise.json; all_pass gates every later run (RB-1).
"""

from __future__ import annotations

import inspect
import json
import math
import re
import subprocess
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.v1ccost import common as C
from ai_trader.research.v1ccost import fund as FU

REWALK = ("BTCUSDT", "LINKUSDT", "HYPEUSDT")


def origin_text(rel: str) -> str:
    return subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def lineno(rel: str, needle: str) -> int | None:
    for i, ln in enumerate(origin_text(rel).splitlines(), 1):
        if needle in ln:
            return i
    return None


# ============================================================================ (a) comparators
def comparators(trades: pl.DataFrame) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.core.config import load
    from ai_trader.research.pktaud import common as PK

    r = load().risk
    k = r["costs"]
    cfg = {"taker": k["taker_bps"], "maker": k["maker_bps"], "slip": k["slippage_bps"], "peg_slip": r["paper_entry"]["slip_bps"]}
    out = {"config": cfg, "config_ok": cfg == C.ENGINE == TS._costs(), "prior_net_r": TS.PRIOR_NET_R, "live_min": r["live_small"]["min_net_expected_r"],
           "c_rt": C.C_RT}
    out["values_ok"] = out["prior_net_r"] == C.PRIOR_NET_R and out["live_min"] == C.LIVE_MIN_NET_ER
    # net_r's denominator = |entry - stop| + entry x C_RT: at exit = entry the numerator is -(c_in + c_out) x entry
    e, s = 100.0, 95.0
    out["c_rt_ok"] = abs(TS.net_r(1, e, s, e, "peg") - (-(C.C_RT) * e) / (abs(e - s) + e * C.C_RT)) < 1e-15
    # net_r on 3 named trades and on all trades = PKTAUD's frozen r_engine
    rows = trades.sort(["entry_ms", "symbol", "spec"])
    picks = {"first BTC trade": rows.filter(pl.col("symbol") == "BTCUSDT").row(0, named=True),
             "first stop exit in the holdout": rows.filter((pl.col("seg") == "HO") & (pl.col("why") == "stop")).row(0, named=True),
             "last signal exit": rows.filter(pl.col("why") == "signal").sort("exit_ms").row(-1, named=True)}
    three = {}
    for name, t in picks.items():
        a = TS.net_r(t["side"], t["entry"], t["stop"], t["exit"], "peg")
        b = PK.r_engine(t["side"], t["entry"], t["stop"], t["exit"])
        three[name] = {"symbol": t["symbol"], "spec": t["spec"], "entry": C.iso(t["entry_ms"]), "exit": C.iso(t["exit_ms"]), "why": t["why"],
                       "net_r_live": a, "r_engine_pktaud": b, "equal": abs(a - b) < 1e-12}
    allv = [abs(TS.net_r(sd, en, st, x, "peg") - PK.r_engine(sd, en, st, x)) for sd, en, st, x in
            zip(trades["side"], trades["entry"], trades["stop"], trades["exit"], strict=True)]
    out["net_r_three"] = three
    out["net_r_all_max_diff"] = float(max(allv))
    out["net_r_ok"] = all(v["equal"] for v in three.values()) and out["net_r_all_max_diff"] < 1e-12
    # where the R numbers and the E[R] prior come from; none carries funding
    net_src = inspect.getsource(TS.net_r)
    stream_src = inspect.getsource(TS.stream)
    rs = "\n".join(p.read_text(encoding="utf-8") for p in sorted((C.ROOT / "crates" / "at-exec" / "src").glob("*.rs")))
    out["code"] = {
        "trend_sleeves.py net_r": lineno("src/ai_trader/agent/trend_sleeves.py", "def net_r("),
        "trend_sleeves.py PRIOR_NET_R": lineno("src/ai_trader/agent/trend_sleeves.py", "PRIOR_NET_R = 0.10"),
        "trend_sleeves.py stream R (closed)": lineno("src/ai_trader/agent/trend_sleeves.py", '"R": net_r(tr["side"]'),
        "session.py expected_r = PRIOR_NET_R": lineno("src/ai_trader/agent/session.py", "expected_r=ts.PRIOR_NET_R"),
        "risk.yaml live_small min_net_expected_r": lineno("config/risk.yaml", "  min_net_expected_r: 0.10"),
        "stress.py r_net funding (D7b)": lineno("src/ai_trader/research/stress.py", "return (d * (x - e) - c_in * e - c_out * x - f * e) / den"),
        "at-bybit market.rs fundingRate": lineno("crates/at-bybit/src/market.rs", 'by_ts.insert(ts, Funding { ts, rate: f(&x["fundingRate"]) });'),
        "net_r mentions 'fund'": len(re.findall(r"fund", net_src, re.IGNORECASE)),
        "stream mentions 'fund'": len(re.findall(r"fund", stream_src, re.IGNORECASE)),
        "crates/at-exec/src mentions 'fund'": len(re.findall(r"fund", rs, re.IGNORECASE)),
    }
    out["code_ok"] = (out["code"]["net_r mentions 'fund'"] == 0 and out["code"]["stream mentions 'fund'"] == 0
                      and out["code"]["crates/at-exec/src mentions 'fund'"] == 0 and all(v is not None for v in out["code"].values()))
    out["prior_source"] = ("PRIOR_NET_R 0.10 = WS16's forward expectation (research/reports/ws16_2026-11-27.md point 5: in-sample +0.33, holdout "
                           "+0.10, shrunk to 0 .. +0.2, central +0.1), computed before D7b added funding to stress.r_net; under D7b the same "
                           "zoo_ew stream read +0.28 R (research/reports/d7f_2026-11-28.md, R-PX-3). The live E[R] gate compares the constant "
                           "with min_net_expected_r 0.10 (inclusive); nothing in the candidate, the engine or the paper book adds funding.")
    return out


def rewalk(trades: pl.DataFrame) -> dict:
    """The live trend_sleeves walk re-run on 3 symbols at AS_OF reproduces their er_trades rows."""
    from ai_trader.agent import trend_sleeves as TS

    res = {}
    keys = ["sleeve", "side", "entry_ms", "exit_ms", "why"]
    for sym in REWALK:
        sg = TS.symbol_signals(sym, C.AS_OF)
        p = TS._path_from_bars(TS._lake().bars(sym, "1h", C.AS_OF))
        got = []
        for name, spec in TS.SLEEVES.items():
            w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, p, start_ms=None, peg=None)
            got += [{"sleeve": name, "side": int(t["side"]), "entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_ms"]), "why": t["why"],
                     "entry": float(t["entry"]), "stop": float(t["stop"]), "exit": float(t["exit"])} for t in w["trades"]]
        TS._SIG.clear()
        TS._PATH.clear()
        g = pl.DataFrame(got).sort(keys)
        e = trades.filter(pl.col("symbol") == sym).select(keys + ["entry", "stop", "exit"]).sort(keys)
        same_keys = g.height == e.height and g.select(keys).equals(e.select(keys))
        maxdiff = float(max((g[c] - e[c]).abs().max() / e[c].abs().max() for c in ("entry", "stop", "exit"))) if same_keys else None
        res[sym] = {"walked": g.height, "er_trades": e.height, "keys_equal": same_keys, "max_rel_px_diff": maxdiff,
                    "ok": bool(same_keys and maxdiff is not None and maxdiff < 1e-12)}
    return {"symbols": res, "ok": all(v["ok"] for v in res.values())}


# ============================================================================ (b) D-ER-FUNDSIGN
def premium_sign() -> dict:
    """Rate vs the mean last-index log premium over the settlement's interval, on every lake symbol with index 1h bars.
    Bybit: rate = P + clamp(interest - P, +-0.05 %) per 8 h, so a positive premium (perp above index) gives a positive rate
    that longs pay. Expect a strongly positive Spearman and sign agreement where |premium| >= 10 bp (beyond the clamp)."""
    from scipy.stats import spearmanr

    syms = sorted(FU.lake().read_asof("bars", C.AS_OF, filters={"venue": "bybit", "price_type": "index", "freq": "1h"},
                                      start=datetime(2026, 12, 1, tzinfo=UTC), columns=["symbol"])["symbol"].unique().to_list())
    per, pooled_r, pooled_p = {}, [], []
    for s in syms:
        a = FU.bars_1h([s], "last").select("tc", pl.col("close").alias("cl"))
        b = FU.bars_1h([s], "index").select("tc", pl.col("close").alias("ci"))
        j = a.join(b, on="tc", how="inner").filter((pl.col("cl") > 0) & (pl.col("ci") > 0)).sort("tc")
        g = FU.funding_table([s])
        if j.height < 100 or g.height < 10:
            continue
        tc = j["tc"].to_numpy().astype(np.int64)
        pr = np.log(j["cl"].to_numpy() / j["ci"].to_numpy())
        cp = np.concatenate([[0.0], np.cumsum(pr)])
        t = g["t"].to_numpy().astype(np.int64)
        rate = g["rate"].to_numpy().astype(float)
        rr, pp, ii = [], [], []
        for k in range(1, len(t)):
            iv = t[k] - t[k - 1]
            lo, hi = np.searchsorted(tc, t[k] - iv, "right"), np.searchsorted(tc, t[k], "right")
            if hi - lo < max(1, int(0.75 * iv / C.H1)):
                continue
            rr.append(rate[k])
            pp.append((cp[hi] - cp[lo]) / (hi - lo))
            ii.append(iv / C.H1)
        if len(rr) < 30:
            continue
        rr, pp, ii = np.array(rr), np.array(pp), np.array(ii)
        big = np.abs(pp) >= 10e-4
        agree = np.sign(rr[big] - 1e-4 * ii[big] / 8.0) == np.sign(pp[big])
        per[s] = {"n": len(rr), "spearman": float(spearmanr(rr, pp).statistic), "n_big": int(big.sum()),
                  "agree_big": float(agree.mean()) if big.any() else None}
        pooled_r.append(rr)
        pooled_p.append(pp)
    R, P = np.concatenate(pooled_r), np.concatenate(pooled_p)
    sp = spearmanr(R, P)
    big = np.abs(P) >= 10e-4
    out = {"symbols": per, "n_symbols": len(per), "pooled_n": len(R), "pooled_spearman": float(sp.statistic), "pooled_p": float(sp.pvalue),
           "pooled_n_big": int(big.sum()), "pooled_agree_big": float((np.sign(R[big] - 1e-4) == np.sign(P[big])).mean()) if big.any() else None,
           "n_symbols_positive": int(sum(v["spearman"] > 0 for v in per.values()))}
    out["ok"] = bool(out["pooled_spearman"] > 0 and out["pooled_p"] < 1e-3 and (out["pooled_agree_big"] or 0) > 0.7)
    return out


def ws10_trades() -> pl.DataFrame:
    from ai_trader.research.micro_ws10 import STRESS_SYMS

    tr = []
    for s in STRESS_SYMS:
        p = C.ROOT / "data" / "research" / "stress" / "trades" / f"{s}.parquet"
        if p.exists():
            tr.append(pl.read_parquet(p).filter((pl.col("unit") == "zoo_ensemble") & (pl.col("variant") == "base") & (pl.col("why") != "end")))
    t = pl.concat(tr, how="vertical_relaxed")
    return t.with_columns(pl.col("entry_ts").dt.epoch("ms").alias("entry_ms"), pl.col("exit_ts").dt.epoch("ms").alias("exit_ms"))


def ws10_rebuild() -> dict:
    """H-WS10-4's zoo_ensemble funding R rebuilt on its own 2,170 closed trades: WS10's convention (settlements in
    (entry, exit], P_s = entry, denominator stress.base_budget) through this programme's primitives, against reprice.json.
    Reported beside it (a seen comparator, not the test sample): the same trades under V1CCOST's window rule and P_s."""
    from ai_trader.research import stress

    t = ws10_trades()
    syms = sorted(t["symbol"].unique().to_list())
    by = FU.load_symbols(syms, as_of=datetime(2026, 11, 28, tzinfo=UTC))
    kind = t["kind"].to_numpy()
    budget = stress.base_budget(kind)
    fr_ws10, fr_v1c, fr_win, fr_px = [], [], [], []
    for r, bud in zip(t.iter_rows(named=True), budget, strict=True):
        sf = by[r["symbol"]]
        a, b = C.settle_slice(sf.t, r["entry_ms"], r["exit_ms"])
        fr_ws10.append(C.funding_r(int(r["side"]), r["entry"], r["stop"], sf.rate[a:b], np.full(b - a, r["entry"]), float(bud)))
        px1 = np.where(np.isfinite(sf.px[a:b]), sf.px[a:b], r["entry"])
        fr_px.append(C.funding_r(int(r["side"]), r["entry"], r["stop"], sf.rate[a:b], px1, float(bud)))
        a2, b2 = C.settle_slice(sf.t, r["entry_ms"], C.window_end(r["exit_ms"], r["why"]))
        fr_win.append(C.funding_r(int(r["side"]), r["entry"], r["stop"], sf.rate[a2:b2], np.full(b2 - a2, r["entry"]), float(bud)))
        px = np.where(np.isfinite(sf.px[a2:b2]), sf.px[a2:b2], r["entry"])
        fr_v1c.append(C.funding_r(int(r["side"]), r["entry"], r["stop"], sf.rate[a2:b2], px, float(bud)))
    ref = json.loads((C.ROOT / "data" / "research" / "ws10" / "results" / "reprice.json").read_text())["zoo_ensemble"]
    m = float(np.mean(fr_ws10))
    stop_ms = t.filter(pl.col("why") == "stop")["exit_ms"].to_numpy()
    return {"n": t.height, "reprice_json": ref["funding_R_mean"], "reprice_n": ref["n_closed"], "rebuilt": m, "abs_diff": abs(m - ref["funding_R_mean"]),
            "ok": bool(t.height == ref["n_closed"] and abs(m - ref["funding_R_mean"]) < 1e-9),
            "v1c_conventions_mean": float(np.mean(fr_v1c)), "window_rule_only_mean": float(np.mean(fr_win)), "settlement_price_only_mean": float(np.mean(fr_px)),
            "v1c_conventions_median": float(np.median(fr_v1c)), "ws10_median": float(np.median(fr_ws10)),
            "v1c_minus_ws10_top1pct_share": float(np.sort(np.array(fr_v1c) - np.array(fr_ws10))[::-1][: max(1, len(fr_v1c) // 100)].sum()
                                                  / max(float(np.sum(np.array(fr_v1c) - np.array(fr_ws10))), 1e-12)), "stress_stop_exit_minute_mod_h": sorted({int(x % C.H1) for x in stop_ms})[:5],
            "note": "WS10's sum uses (entry, exit] and P_s = entry; V1CCOST ends stop windows at exit_ms - 1h and prices settlements at mark / last"}


def side_convention() -> dict:
    """trend_sleeves.walk: side = +1 when s > 0 (long), P&L = side x (exit - entry); funding paid = side x rate x P_s."""
    from ai_trader.agent import trend_sleeves as TS

    close_ms = np.array([0, 4, 8, 12]) * C.H1
    close = np.array([100.0, 101.0, 102.0, 103.0])
    path = {"ts": np.arange(0, 16) * C.H1, "o": np.full(16, 100.5), "h": np.full(16, 101.0), "l": np.full(16, 100.0), "c": np.full(16, 100.5)}
    w = TS.walk(close_ms, close, np.array([0.5, 0.5, 0.5, -0.5]), np.full(4, 0.05), path)
    long_side = w["trades"][0]["side"] if w["trades"] else None
    pays = C.funding_cost_frac(1, np.array([1e-4]), np.array([100.0]), 100.0)
    rec = C.funding_cost_frac(-1, np.array([1e-4]), np.array([100.0]), 100.0)
    return {"walk_side_for_positive_s": long_side, "long_pays_positive_rate": pays, "short_receives": rec,
            "ok": bool(long_side == 1 and pays > 0 and rec < 0)}


# ============================================================================ (c) mechanics and counts
def mechanics(trades: pl.DataFrame, by: dict) -> dict:
    w = FU.windows(trades, by)
    d = pl.concat([trades, w], how="horizontal")
    allt = np.concatenate([v.t for v in by.values()])
    hrs = pl.Series((allt % C.DAY) // C.H1).value_counts().sort("").to_dicts() if len(allt) else []
    ivs = np.concatenate([v.interval_h[1:] for v in by.values() if len(v.t) > 1])
    out = {"n_trades": d.height,
           "by_spec_seg": {f"{s}|{g}": int(d.filter((pl.col("spec") == s) & (pl.col("seg") == g)).height) for s in ("A", "B") for g in ("IS", "HO")},
           "by_seg": {g: int(d.filter(pl.col("seg") == g).height) for g in ("IS", "HO")},
           "weeks_with_trades": {g: int(d.filter(pl.col("seg") == g)["week"].n_unique()) for g in ("IS", "HO")},
           "weeks_calendar": {g: int(d.filter(pl.col("seg") == g)["week"].max() - d.filter(pl.col("seg") == g)["week"].min() + 1) for g in ("IS", "HO")},
           "by_side_seg": {f"{s}|{g}": int(d.filter((pl.col("side") == s) & (pl.col("seg") == g)).height) for s in (1, -1) for g in ("IS", "HO")},
           "by_why": {k: int(v) for k, v in d.group_by("why").len().iter_rows()},
           "first_entry": C.iso(d["entry_ms"].min()), "last_exit": C.iso(d["exit_ms"].max()),
           "hold_h_median": float(((d["exit_ms"] - d["entry_ms"]) / C.H1).median()),
           "settlements_lake": len(allt), "settlement_hours_utc": hrs,
           "interval_h_counts": {str(k): int(v) for k, v in zip(*np.unique(ivs, return_counts=True), strict=True)},
           "settle_per_trade": {"median": float(d["n_settle"].median()), "p10": float(d["n_settle"].quantile(0.1)), "p90": float(d["n_settle"].quantile(0.9)),
                                "zero": int((d["n_settle"] == 0).sum()), "total": int(d["n_settle"].sum())},
           "price_source": {k: int(d[k].sum()) for k in ("n_mark", "n_last", "n_fallback", "n_entry_px")},
           "interval_in_windows": {"8h": int(d["n_iv8"].sum()), "lt8h": int(d["n_iv_lt8"].sum())},
           "entries_at_a_settlement_instant": int(d["settle_at_entry"].sum()),
           "stop_exits_with_settlement_at_recorded_exit_ms": int(d["stop_settle_at_exit"].sum()),
           "min_denominator_over_entry": float(((d["entry"] - d["stop"]).abs() / d["entry"] + C.C_RT).min()),
           "funding_first_per_symbol": {s: C.iso(int(v.t[0])) for s, v in by.items() if len(v.t)},
           "trades_before_first_settlement": int(sum(int(r["entry_ms"]) < int(by[r["symbol"]].t[0]) for r in d.iter_rows(named=True)))}
    by_year = d.with_columns(pl.from_epoch("entry_ms", time_unit="ms").dt.year().alias("y")).group_by("y").len().sort("y")
    out["by_entry_year"] = {int(a): int(b) for a, b in by_year.iter_rows()}
    out["max_gap_h_per_symbol"] = {s: float(np.nanmax(v.interval_h)) for s, v in by.items() if len(v.t) > 1}
    out["ok"] = bool(out["n_trades"] == 4941 and out["settle_per_trade"]["zero"] < out["n_trades"] and out["trades_before_first_settlement"] == 0
                     and max(out["max_gap_h_per_symbol"].values()) <= 8.0 and out["price_source"]["n_entry_px"] == 0)
    return out


def panel_counts() -> dict:
    """TRT-TRENDFUND's broad panel: coins, files, duplicates, and the eligible coins per segment (both halves with eligible
    days >= MIN_DAY_SHARE of the half's calendar days). Counts only."""
    from ai_trader.research.v1ccost import trendfund as TF

    u = json.loads((C.ALLP / "universe.json").read_text(encoding="utf-8"))
    types = {}
    for v in u["symbols"].values():
        types[v["type"]] = types.get(v["type"], 0) + 1
    pan = TF.panel(counts_only=True)
    elig = {g: TF.eligible(pan, g) for g in ("IS", "HO")}
    return {"universe_as_of": u["as_of"], "symbols": u["n"], "types": types, "status_closed": u["n_closed"], "crypto_candidates": pan["n_candidates"],
            "with_data": pan["n_with_data"], "dup_funding_ts": pan["dup_funding"], "dup_kline_ts": pan["dup_kline"],
            "half_days": {g: [int((b - a).days) for a, b in C.HALVES[g]] for g in ("IS", "HO")},
            "eligible": {g: len(elig[g]) for g in ("IS", "HO")}, "eligible_closed": {g: sum(u["symbols"][s]["status"] == "Closed" for s in elig[g]) for g in ("IS", "HO")},
            "eligible_universe_L": {g: sum(s in elig[g] for s in __import__("ai_trader.agent.trend_sleeves", fromlist=["UNIVERSE_L"]).UNIVERSE_L) for g in ("IS", "HO")},
            "eligible_days_median": {g: pan["days_median"](elig[g], g) for g in ("IS", "HO")},
            "ok": bool(min(len(elig["IS"]), len(elig["HO"])) >= 100)}


# ============================================================================ (d) metric sanity
def sanity() -> dict:
    out = {}
    out["zero_settlements"] = C.funding_r(1, 100.0, 95.0, np.zeros(0), np.zeros(0)) == 0.0
    v = C.funding_r(1, 100.0, 100.0, np.array([1e-4]), np.array([100.0]))
    out["stop_at_entry_finite"] = bool(np.isfinite(v) and abs(v - 1e-4 / C.C_RT) < 1e-12)
    t = C.er_segment_test(np.full(50, 0.05), np.repeat(np.arange(10), 5))
    out["constant_floor"] = bool(abs(t["p_gt0"] - 1 / (C.N_BOOT + 1)) < 1e-15 and t["pass"] and not t["contra"])
    t0 = C.er_segment_test(np.zeros(0), np.zeros(0))
    out["empty"] = t0["n"] == 0 and not t0["pass"]
    t1 = C.er_segment_test(np.full(30, 0.001), np.repeat(np.arange(6), 5))
    out["small_contra"] = bool(t1["contra"] and not t1["pass"])
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    m1, m2 = rng.normal(size=300), rng.normal(size=300)
    tt = C.trait_test(a, a + 0.01 * rng.normal(size=300), m1, m2)
    out["trait_perfect"] = bool(tt["rho"] > 0.99 and tt["pass"] and abs(tt["p_perm"] - 1 / (C.N_BOOT + 1)) < 1e-15)
    tn = C.trait_test(rng.normal(size=300), rng.normal(size=300), m1, m2)
    out["trait_null"] = bool(abs(tn["rho"]) < 0.2 and not tn["pass"])
    out["trait_tiny"] = C.trait_test(np.ones(3), np.ones(3), np.ones(3), np.ones(3))["rho"] is None
    # a coin whose funding is pure scale: d proportional to m -> the control removes it
    m = np.exp(rng.normal(size=300))
    out["trait_scale_removed"] = bool(abs(C.trait_test(m, m * 1.0001, m, m)["rho"] or 0.0) < 1e-6 or C.trait_test(m, m * 1.0001, m, m)["rho"] is None)
    out["ok"] = all(out.values())
    return out


# ============================================================================ (e) pilots and power
def _power(mu: float, se: float, material: float = C.MATERIAL_R) -> float:
    from scipy.stats import norm

    return float(norm.sf((max(material, 1.6448536269514722 * se) - mu) / se))


def pilots(trades: pl.DataFrame) -> dict:
    """(1) PKTAUD's gold pilot trades (outside L; never in the test): F_R mean and SEs per segment. (2) H-WS10-4's own trades
    (a seen comparator overlapping the test coins): per-trade sd, week-clustered SE and stationary-bootstrap SE per segment,
    means withheld. Projected SE on the test counts = sd x sqrt(design effect / n); power of the registered rule at 0.037 R
    (H-WS10-4) and 0.03 R."""
    from ai_trader.research import stress

    out = {}
    p = pl.read_parquet(C.PKT / "er_pilot.parquet")
    by = FU.load_symbols(sorted(p["symbol"].unique().to_list()))
    pf = FU.funding_per_trade(p, by)
    out["gold_pilot"] = {}
    for g in ("IS", "HO"):
        x = pf.filter(pl.col("seg") == g)
        t = C.er_segment_test(x["F_R"].to_numpy(), x["week"].to_numpy(), seed=C.SEED + 900)
        out["gold_pilot"][g] = {k: t[k] for k in ("n", "G", "mean", "se_cr1", "boot_sd")} | {"sd": float(x["F_R"].std())}
    t = ws10_trades()
    syms = sorted(t["symbol"].unique().to_list())
    by = FU.load_symbols(syms)
    budget = stress.base_budget(t["kind"].to_numpy())
    fr = []
    for r, bud in zip(t.iter_rows(named=True), budget, strict=True):
        sf = by[r["symbol"]]
        a, b = C.settle_slice(sf.t, r["entry_ms"], C.window_end(r["exit_ms"], r["why"]))
        px = np.where(np.isfinite(sf.px[a:b]), sf.px[a:b], r["entry"])
        fr.append(C.funding_r(int(r["side"]), r["entry"], r["stop"], sf.rate[a:b], px, float(bud)))
    t = t.with_columns(pl.Series("F_R", fr), (pl.col("entry_ms") // C.WEEK).alias("week"),
                       pl.when(pl.col("entry_ms") < C.ms(C.CUT)).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("sg"))
    out["ws10_pilot"] = {}
    tgt = {g: int(trades.filter(pl.col("seg") == g).height) for g in ("IS", "HO")}
    for g in ("IS", "HO"):
        x = t.filter(pl.col("sg") == g)
        tt = C.er_segment_test(x["F_R"].to_numpy(), x["week"].to_numpy(), seed=C.SEED + 901)
        sd = float(x["F_R"].std())
        se = max(tt["se_cr1"], tt["boot_sd"])
        deff = (se**2) * x.height / sd**2 if sd > 0 else None
        se_t = sd * math.sqrt(deff / tgt[g]) if deff else None
        out["ws10_pilot"][g] = {"n": x.height, "G": tt["G"], "sd": sd, "se_cr1": tt["se_cr1"], "boot_sd": tt["boot_sd"], "design_effect": deff,
                                "target_n": tgt[g], "projected_se": se_t,
                                "power_at_0.037": _power(C.H_WS10_4_R, se_t) if se_t else None, "power_at_0.03": _power(0.03, se_t) if se_t else None,
                                "power_at_0.025": _power(0.025, se_t) if se_t else None}
    # TRT-TRENDFUND: Fisher SE at the eligible counts (the premise's panel_counts), power of the registered rule at rho 0.3
    return out


def trait_power(n: int, rho: float) -> float:
    from scipy.stats import norm

    se = 1.0 / math.sqrt(max(n - 5, 1))
    return float(norm.sf((max(math.atanh(C.RHO_MIN), 1.6448536269514722 * se) - math.atanh(rho)) / se))


def main() -> None:
    t0 = datetime.now(UTC)
    trades = pl.read_parquet(C.PKT / "er_trades.parquet")
    res: dict = {"version": C.VERSION, "as_of": C.AS_OF, "run_utc": t0}
    C.log("comparators")
    res["a_comparators"] = comparators(trades)
    C.log("rewalk")
    res["a_rewalk"] = rewalk(trades)
    C.log("fundsign")
    res["b_fundsign"] = {"ingestion": {"market.rs line": res["a_comparators"]["code"]["at-bybit market.rs fundingRate"],
                                       "note": "Bybit's /v5/market/funding/history fundingRate is stored unchanged as lake funding.rate"},
                         "documented": "Bybit: a positive funding rate means long positions pay short positions",
                         "premium": premium_sign(), "side": side_convention()}
    C.log("ws10 rebuild")
    res["b_fundsign"]["ws10_rebuild"] = ws10_rebuild()
    res["b_fundsign"]["ok"] = bool(res["b_fundsign"]["premium"]["ok"] and res["b_fundsign"]["side"]["ok"] and res["b_fundsign"]["ws10_rebuild"]["ok"])
    C.log("mechanics")
    syms = sorted(trades["symbol"].unique().to_list())
    by = FU.load_symbols(syms)
    res["c_mechanics"] = mechanics(trades, by)
    C.log("panel")
    res["c_panel"] = panel_counts()
    res["d_sanity"] = sanity()
    C.log("pilots")
    res["e_pilots"] = pilots(trades)
    res["e_pilots"]["trait_power"] = {g: {"n": res["c_panel"]["eligible"][g], "power_rho_0.3": trait_power(res["c_panel"]["eligible"][g], 0.3),
                                          "power_rho_0.25": trait_power(res["c_panel"]["eligible"][g], 0.25),
                                          "fisher_se": 1 / math.sqrt(max(res["c_panel"]["eligible"][g] - 5, 1))} for g in ("IS", "HO")}
    gates = {"config": res["a_comparators"]["config_ok"] and res["a_comparators"]["values_ok"] and res["a_comparators"]["c_rt_ok"],
             "net_r": res["a_comparators"]["net_r_ok"], "code": res["a_comparators"]["code_ok"], "rewalk": res["a_rewalk"]["ok"],
             "fundsign": res["b_fundsign"]["ok"], "mechanics": res["c_mechanics"]["ok"], "panel": res["c_panel"]["ok"], "sanity": res["d_sanity"]["ok"]}
    res["gates"] = gates
    res["all_pass"] = all(gates.values())
    res["counts"] = {"er": res["c_mechanics"]["by_spec_seg"], "panel": res["c_panel"]["eligible"]}
    res["seconds"] = (datetime.now(UTC) - t0).total_seconds()
    C.save("premise.json", res)
    print(json.dumps(C.jsonable({"gates": gates, "all_pass": res["all_pass"]}), indent=1))


if __name__ == "__main__":
    main()
