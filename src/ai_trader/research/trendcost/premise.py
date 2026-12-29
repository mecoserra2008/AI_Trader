"""D-TRENDCOST-P (charter v3 PS-1 / RB-1): reproductions, mechanics, counts, proxy checks and pilots, before registration.
No statistic on any TRENDCOST target: the AUD-LATCOST lag moves after the close and the OSA-ERFUND-FC forecast errors are
never summarised here (coverage counts only; the pilots use pre-close and pre-entry placebo windows and keep only SEs).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name trendcost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendcost.premise

(a) the trade sample: er_trades counts and hash; 3 symbols re-walked by pktaud.ermeas.symbol_trades (frozen trend code)
    equal er_trades row for row; D-KILL-1's spec A 2,170 trades (and spec B 2,734) with their mean net R rebuilt from the
    trades closed by trend_sleeves.FORWARD_START.
(b) V1CCOST: F_R rebuilt for all 4,941 trades by v1ccost.fund at its read time equals er_fund.parquet (so AUD-ER-FUND's
    published 0.0504 / 0.0185 R stand); three trades listed; D-FUND-BASE's cells re-derived; D-V1C-FWDFUND's result read.
(c) entry-lag mechanics from the live code (slots, deadline, peg window, the paper fill's effective_ts, the stop unit) and
    the recorded posting lags (COSTSESS's 179 sessions reproduced; every recorded AI session listed).
(d) counts per segment and arm; (e) proxy checks (unsigned moves at every 4h close: Binance vs Bybit at 60 min, Binance vs
    Bybit flow_1m at 13 min); (f) metric sanity (sigma_4h; the registered 0.02 R bound in bp and sigma_4h, round 6's 0.02 sigma_4h in bp and R); (g) OSA-ERFUND-FC counts and
    burn-in; (h) pilots (placebo SEs and powers).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.trendcost import common as C
from ai_trader.research.trendcost import data as D

REWALK = ("BTCUSDT", "LINKUSDT", "HYPEUSDT")
D_KILL_1 = {"trend_zoo_ew": (2170, 0.3902687728252224), "trend_tsmom30": (2734, 0.3512682696652244)}
V1C_PUBLISHED = {"IS": 0.05042813465217, "HO": 0.018526487219734374}
PKT_COUNTS = {"A|IS": 2039, "A|HO": 157, "B|IS": 2558, "B|HO": 187}
COSTSESS_POST = {"n": 179, "asof_median": 9.233333333333333, "post_median": 13.2167, "post_p10": 10.826643333333333, "post_p90": 23.578310000000016}
# PS-1 (b) proxy rule, fixed here before the checks ran: Binance's 60-minute move tracks Bybit's (all 4h closes, unsigned)
PROXY_RHO, PROXY_MED_BP, PROXY_MEAN_BP = 0.95, 5.0, 0.5
FLOW_RHO, FLOW_MEAN_BP = 0.90, 0.5
MIN_IS, MIN_HO = 1000, 100


def sha256(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def a_sample() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.pktaud import ermeas as EM

    d = pl.read_parquet(C.PKT / "er_trades.parquet")
    counts = {f"{s}|{g}": int(d.filter((pl.col("spec") == s) & (pl.col("seg") == g)).height) for s in ("A", "B") for g in ("IS", "HO")}
    key = ["sleeve", "entry_ms", "exit_ms", "side", "entry", "stop", "exit", "why"]
    rew = {}
    for s in REWALK:
        w = pl.DataFrame(EM.symbol_trades(s)).select(key).sort(["sleeve", "entry_ms"])
        e = d.filter(pl.col("symbol") == s).select(key).sort(["sleeve", "entry_ms"])
        eq = w.height == e.height and all(w[c].equals(e[c]) for c in key)
        rew[s] = {"walked": w.height, "er_trades": e.height, "equal": bool(eq)}
        C.log("rewalk", s, rew[s])
    fs = C.ms(TS.FORWARD_START)
    kill = {}
    # D-KILL-1 rebuilt with its own code (dchk5.trend.historical_stream: trend_sleeves.stream at FORWARD_START, start 2019,
    # walk_start None; nothing written). stream's 1h stop path (path_1h / prefetch) starts at WALK_START, so that walk checks
    # no stop before 2025-11-27: its trades are not er_trades' (counted here, not a gate on er_trades).
    from ai_trader.research.dchk5 import trend as DT

    R = DT.historical_stream()
    for name, (n_pub, m_pub) in D_KILL_1.items():
        r = np.asarray(R[name], float)
        x = d.filter((pl.col("sleeve") == name) & (pl.col("exit_ms") <= fs))
        kill[name] = {"n": int(len(r)), "mean_R": float(r.mean()), "published_n": n_pub, "published_mean": m_pub,
                      "equal": bool(len(r) == n_pub and abs(float(r.mean()) - m_pub) < 1e-9),
                      "er_trades_closed_by_FORWARD_START": x.height,
                      "er_trades_mean_R_closed_by_FORWARD_START": float(np.mean([TS.net_r(a, b, c, e_) for a, b, c, e_ in zip(x["side"], x["entry"], x["stop"], x["exit"], strict=True)])),
                      "er_trades_stop_exits_before_WALK_START": int(x.filter((pl.col("why") == "stop") & (pl.col("exit_ms") < C.ms(TS.WALK_START))).height)}
    TS._SIG.clear()
    TS._PATH.clear()
    return {"sha256": sha256(C.PKT / "er_trades.parquet"), "rows": d.height, "counts": counts, "counts_ok": counts == PKT_COUNTS,
            "rewalk": rew, "rewalk_ok": all(v["equal"] for v in rew.values()), "d_kill_1": kill, "d_kill_1_ok": all(v["equal"] for v in kill.values())}


def b_v1ccost(by: dict) -> dict:
    from ai_trader.research.v1ccost import common as V
    from ai_trader.research.v1ccost import fund as FU

    d = pl.read_parquet(C.PKT / "er_trades.parquet")
    f = FU.funding_per_trade(d, by)
    ref = pl.read_parquet(C.V1C / "er_fund.parquet")
    k = ["symbol", "sleeve", "entry_ms"]
    j = f.select(*k, "F_R", "F").join(ref.select(*k, pl.col("F_R").alias("F_R_ref"), pl.col("F").alias("F_ref")), on=k, how="inner")
    diff = float((j["F_R"] - j["F_R_ref"]).abs().max())
    means = {g: float(ref.filter(pl.col("seg") == g)["F_R"].mean()) for g in ("IS", "HO")}
    three = j.sort(["symbol", "entry_ms"]).filter(pl.col("symbol").is_in(list(REWALK))).group_by("symbol", maintain_order=True).head(1).to_dicts()
    # D-FUND-BASE re-derived (ideation11.dchecks.d_fund_base's logic; its writer is not called)
    rows = []
    for r in d.iter_rows(named=True):
        sf = by[r["symbol"]]
        a, b = V.settle_slice(sf.t, r["entry_ms"], V.window_end(r["exit_ms"], r["why"]))
        rate, iv = sf.rate[a:b], sf.interval_h[a:b]
        px = np.where(np.isfinite(sf.px[a:b]), sf.px[a:b], r["entry"])
        bl = C.BASE_RATE_8H * iv / 8.0
        isb = np.isfinite(bl) & (np.abs(rate - bl) <= 1e-12)
        rows.append({"seg": r["seg"], "side": r["side"], "n": b - a, "n_base": int(isb.sum()),
                     "F_R": V.funding_r(r["side"], r["entry"], r["stop"], rate, px, V.C_RT),
                     "F_R_base": V.funding_r(r["side"], r["entry"], r["stop"], np.where(isb, rate, 0.0), px, V.C_RT)})
    T = pl.DataFrame(rows)
    hl = T.filter((pl.col("seg") == "HO") & (pl.col("side") == 1))
    fb = {"HO_long_settlements": int(hl["n"].sum()), "HO_long_baseline_settlements": int(hl["n_base"].sum()),
          "HO_long_share_base": float(hl["F_R_base"].sum() / hl["F_R"].sum())}
    pub = json.loads((C.I11 / "D-FUND-BASE.json").read_text(encoding="utf-8"))["cells"]["HO|long"]
    fb_ok = (fb["HO_long_settlements"] == pub["settlements"] and fb["HO_long_baseline_settlements"] == pub["baseline_settlements"]
             and abs(fb["HO_long_share_base"] - pub["F_R_share_base"]) < 1e-9)
    fw = json.loads((C.I11 / "D-V1C-FWDFUND.json").read_text(encoding="utf-8"))
    return {"rows_joined": j.height, "max_abs_diff_F_R": diff, "F_R_equal": bool(j.height == d.height and diff <= 1e-12),
            "published_means": V1C_PUBLISHED, "means_er_fund": means,
            "means_ok": all(abs(means[g] - V1C_PUBLISHED[g]) < 1e-9 for g in means), "three_trades": three,
            "d_fund_base": fb | {"published": {k: pub[k] for k in ("settlements", "baseline_settlements", "F_R_share_base")}, "equal": bool(fb_ok)},
            "d_v1c_fwdfund": {"result": fw.get("result"), "premise": fw.get("premise"), "match": fw.get("result") == "match"}}


def _grep(path: str, rx: str) -> list[str]:
    txt = (C.ROOT / path).read_text(encoding="utf-8").splitlines()
    return [f"{path}:{i + 1}: {s.strip()[:160]}" for i, s in enumerate(txt) if re.search(rx, s)]


def c_mechanics() -> dict:
    from ai_trader.agent import decision as DEC
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.costsess import pegt as PG

    code = {"SLOT_HOURS": list(DEC.SLOT_HOURS), "DEADLINE_min": DEC.DEADLINE.total_seconds() / 60, "PEG_WINDOW_MIN": TS.PEG_WINDOW_MIN,
            "STOP_K": TS.STOP_K, "THETA": TS.THETA,
            "effective_ts": _grep("crates/atx/src/exec_intents.rs", r"fn effective_ts|div_euclid\(bar_ms\)"),
            "paper_fill_doc": _grep("src/ai_trader/agent/trend_sleeves.py", r"next 1h open"),
            "rule_exit_doc": _grep("src/ai_trader/agent/trend_sleeves.py", r"rule exit sent by the harness at prepare")}
    posts = PG.posting_times()
    la = np.array([(p["asof_ms"] - p["close_ms"]) / C.MIN for p in posts])
    lp = np.array([(p["post_ms"] - p["close_ms"]) / C.MIN for p in posts])
    rep = {"n": len(posts), "asof_median": float(np.median(la)), "post_median": float(np.median(lp)), "post_p10": float(np.quantile(lp, 0.1)),
           "post_p90": float(np.quantile(lp, 0.9))}
    rep_ok = rep["n"] == COSTSESS_POST["n"] and all(abs(rep[k] - COSTSESS_POST[k]) < 1e-3 for k in rep if k != "n")
    allp = D.posting_all()
    lpa = np.array([(p["post_ms"] - p["close_ms"]) / C.MIN for p in allp])
    return {"code": code, "costsess_posting": rep, "costsess_published": COSTSESS_POST, "costsess_ok": bool(rep_ok),
            "lag_primary_rule": "floor(median decided_at lag) on the minute grid", "lag_primary": C.LAG_PRIMARY,
            "lag_primary_ok": int(np.floor(rep["post_median"])) == C.LAG_PRIMARY,
            "posting_all": {"n": len(allp), "first": C.iso(allp[0]["close_ms"]) if allp else None, "last": C.iso(allp[-1]["close_ms"]) if allp else None,
                            "median": float(np.median(lpa)) if len(lpa) else None, "p90": float(np.quantile(lpa, 0.9)) if len(lpa) else None},
            "posts": allp}


def sigma_check(T: pl.DataFrame) -> dict:
    """sigma recovered from the stop equals trend_sleeves' stop sigma at the entry close (3 trades of the rewalk symbols)."""
    from ai_trader.agent import trend_sleeves as TS

    out = []
    for s in REWALK:
        x = T.filter(pl.col("symbol") == s).sort("entry_ms").head(1).row(0, named=True)
        sg = TS.symbol_signals(s, C.AS_OF)
        i = int(np.searchsorted(sg.close_ms, x["entry_ms"]))
        out.append({"symbol": s, "entry": C.iso(x["entry_ms"]), "sigma_from_stop": x["sigma4"], "sigma_walk": float(sg.sigma4[i]),
                    "abs_diff": abs(x["sigma4"] - float(sg.sigma4[i]))})
        TS._SIG.clear()
        TS._PATH.clear()
    return {"rows": out, "ok": all(r["abs_diff"] < 1e-12 for r in out)}


def proxy_checks(bin_syms: list[str], bin_end_ms: int) -> dict:
    res = {}
    parts = []
    for s in bin_syms:
        parts.append(D.closes_proxy(s, C.ms(C.IS_START), bin_end_ms))
        C.log("proxy", s)
    P = pl.concat(parts)
    for g, lo, hi in (("IS", C.ms(C.IS_START), C.ms(C.CUT)), ("HO", C.ms(C.CUT), bin_end_ms)):
        x = P.filter((pl.col("t") >= lo) & (pl.col("t") < hi)).drop_nulls().filter(pl.col("x_bin60").is_finite() & pl.col("x_byb60").is_finite())
        a, b = x["x_bin60"].to_numpy(), x["x_byb60"].to_numpy()
        res[g] = {"n": int(len(a)), "pearson": float(np.corrcoef(a, b)[0, 1]), "median_abs_diff_bp": float(np.median(np.abs(a - b))),
                  "mean_diff_bp": float(np.mean(a - b)), "p95_abs_diff_bp": float(np.quantile(np.abs(a - b), 0.95)),
                  "sd_bin_bp": float(np.std(a)), "sd_byb_bp": float(np.std(b))}
        res[g]["pass"] = bool(res[g]["pearson"] >= PROXY_RHO and res[g]["median_abs_diff_bp"] <= PROXY_MED_BP and abs(res[g]["mean_diff_bp"]) <= PROXY_MEAN_BP)
    # flow_1m (Bybit) vs Binance at 13 minutes, every 4h close the collector covered (November-December)
    lo = C.ms(datetime(2026, 11, 1, tzinfo=UTC))
    F = D.flow_1m_closes(bin_syms, lo, bin_end_ms)
    fl = []
    for (s,), g in F.group_by("symbol"):
        t, c = g["t"].to_numpy(), g["close"].to_numpy().astype(float)
        sub = P.filter((pl.col("symbol") == s) & (pl.col("t") >= lo))
        cl = sub["t"].to_numpy()
        f0 = D._exact(t, c, cl - C.MIN)
        f13 = D._exact(t, c, cl + 12 * C.MIN)
        fl.append(pl.DataFrame({"symbol": s, "t": cl, "x_flow13": np.log(f13 / f0) * 1e4, "x_bin13": sub["x_bin13"].to_numpy()}))
    Fx = pl.concat(fl).filter(pl.col("x_flow13").is_finite() & pl.col("x_bin13").is_finite()) if fl else pl.DataFrame()
    if Fx.height:
        a, b = Fx["x_bin13"].to_numpy(), Fx["x_flow13"].to_numpy()
        res["flow13"] = {"n": int(len(a)), "symbols": int(Fx["symbol"].n_unique()), "first": C.iso(int(Fx["t"].min())), "last": C.iso(int(Fx["t"].max())),
                         "pearson": float(np.corrcoef(a, b)[0, 1]), "median_abs_diff_bp": float(np.median(np.abs(a - b))), "mean_diff_bp": float(np.mean(a - b))}
        res["flow13"]["pass"] = bool(res["flow13"]["pearson"] >= FLOW_RHO and abs(res["flow13"]["mean_diff_bp"]) <= FLOW_MEAN_BP)
    else:
        res["flow13"] = {"n": 0, "pass": False}
    res["rule"] = {"proxy": {"pearson_min": PROXY_RHO, "median_abs_diff_bp_max": PROXY_MED_BP, "abs_mean_diff_bp_max": PROXY_MEAN_BP},
                   "flow13": {"pearson_min": FLOW_RHO, "abs_mean_diff_bp_max": FLOW_MEAN_BP},
                   "on_fail": "premise fails (all_pass false): the Binance minute proxy is not used and the block is re-specified"}
    res["pass"] = bool(res["IS"]["pass"] and res["HO"]["pass"] and res["flow13"]["pass"])
    return res


def lag_counts(L: pl.DataFrame) -> dict:
    """Coverage counts only (finite prices at each offset; no move is computed)."""
    out = {}
    for g in ("pre", "IS", "HO"):
        x = L.filter(pl.col("lat_seg") == g)
        r = {"trades": x.height, "days": int(x["eday"].n_unique()) if x.height else 0}
        ok0 = x["b0"].is_finite() if x.height else pl.Series([], dtype=pl.Boolean)
        for o in (C.LAG_PRIMARY, *C.LAG_ARMS, C.LAG_PAPER):
            col = f"b{o}"
            r[f"bin_{o}"] = int((ok0 & x[col].is_finite()).sum()) if x.height else 0
        r["bybit_paper"] = int((x["y_open60"].is_finite() & x["y_close0"].is_finite()).sum()) if x.height else 0
        r["entry_equals_bybit_close"] = int(((x["y_close0"] - x["entry"]).abs() <= 1e-12 * x["entry"].abs()).sum()) if x.height else 0
        sx = x.filter(pl.col("why") == "signal")
        r["signal_exits"] = sx.height
        r["signal_exits_bin13"] = int((sx["xb0"].is_finite() & sx[f"xb{C.LAG_PRIMARY}"].is_finite()).sum()) if sx.height else 0
        r["signal_exits_bybit60"] = int((sx["xy_open60"].is_finite() & sx["xy_close0"].is_finite()).sum()) if sx.height else 0
        r["real_post_matched"] = int(x["b_post"].is_finite().sum()) if x.height else 0
        r["by_spec_bin13"] = {s: int(((x["spec"] == s) & ok0 & x[f"b{C.LAG_PRIMARY}"].is_finite()).sum()) for s in ("A", "B")} if x.height else {}
        r["no_binance_symbols_trades"] = int((~ok0).sum()) if x.height else 0
        out[g] = r
    return out


def sanity(L: pl.DataFrame) -> dict:
    out = {}
    for g in ("IS", "HO"):
        x = L.filter(pl.col("lat_seg") == g)
        s = x["sigma4"].to_numpy()
        rps = (x["sigma4"] * x["entry"] / ((x["entry"] - x["stop"]).abs() + x["entry"] * C.C_RT)).to_numpy()   # R per sigma_4h unit
        out[g] = {"sigma4_median_bp": float(np.median(s) * 1e4), "sigma4_p10_bp": float(np.quantile(s, 0.1) * 1e4), "sigma4_p90_bp": float(np.quantile(s, 0.9) * 1e4),
                  "sigma4_min_bp": float(s.min() * 1e4), "sigma4_finite": bool(np.isfinite(s).all() and (s > 0).all()),
                  "R_per_sigma_median": float(np.median(rps)),
                  # registered bound 0.02 R: in bp of price per trade = 0.02 x (|entry - stop| + entry x c_rt) / entry
                  "R_bound_bp_median": float(np.median(C.TOST_R * ((x["entry"] - x["stop"]).abs() / x["entry"] + C.C_RT).to_numpy()) * 1e4),
                  "R_bound_bp_p10": float(np.quantile(C.TOST_R * ((x["entry"] - x["stop"]).abs() / x["entry"] + C.C_RT).to_numpy(), 0.1) * 1e4),
                  "R_bound_bp_p90": float(np.quantile(C.TOST_R * ((x["entry"] - x["stop"]).abs() / x["entry"] + C.C_RT).to_numpy(), 0.9) * 1e4),
                  "R_bound_in_sigma_median": float(C.TOST_R / np.median(rps)),
                  # the round-6 arm 0.02 sigma_4h
                  "sigma_bound_bp_median": float(C.TOST_SIGMA * np.median(s) * 1e4), "sigma_bound_R_median": float(C.TOST_SIGMA * np.median(rps))}
    return out


def pilots_lat(L: pl.DataFrame) -> dict:
    """Placebo windows before the close (never the target): side x ln(P_close / P_close-13min) / sigma on Binance and
    side x ln(close / open) of the Bybit 1h bar ending at the close; day-cluster bootstrap SD on the primary samples."""
    out = {}
    for g in ("IS", "HO"):
        x = L.filter((pl.col("lat_seg") == g) & pl.col("b0").is_finite() & pl.col(f"b{C.LAG_PRIMARY}").is_finite() & pl.col(f"bm{C.LAG_PRIMARY}").is_finite())
        y = C.lag_move(x["side"].to_numpy(), x[f"bm{C.LAG_PRIMARY}"].to_numpy(), x["b0"].to_numpy(), x["sigma4"].to_numpy())
        d = C.cluster_boot_means(y, x["eday"].to_numpy(), seed=C.SEED + 901)
        se = float(np.std(d, ddof=1))
        xp = L.filter((pl.col("lat_seg") == g) & pl.col("y_open_m60").is_finite() & pl.col("y_close0").is_finite())
        yp = C.lag_move(xp["side"].to_numpy(), xp["y_open_m60"].to_numpy(), xp["y_close0"].to_numpy(), xp["sigma4"].to_numpy())
        dp = C.cluster_boot_means(yp, xp["eday"].to_numpy(), seed=C.SEED + 902)
        sep = float(np.std(dp, ddof=1))
        # the same placebo windows in R (net_r's denominator; entering at the placebo-moved price with the same stop distance)
        yr = C.lag_move_r(x["side"].to_numpy(), x["entry"].to_numpy(), x["stop"].to_numpy(), x["entry"].to_numpy() * x["b0"].to_numpy() / x[f"bm{C.LAG_PRIMARY}"].to_numpy())
        ser = float(np.std(C.cluster_boot_means(yr, x["eday"].to_numpy(), seed=C.SEED + 903), ddof=1))
        ypr = C.lag_move_r(xp["side"].to_numpy(), xp["entry"].to_numpy(), xp["stop"].to_numpy(), xp["entry"].to_numpy() * xp["y_close0"].to_numpy() / xp["y_open_m60"].to_numpy())
        sepr = float(np.std(C.cluster_boot_means(ypr, xp["eday"].to_numpy(), seed=C.SEED + 904), ddof=1))
        out[g] = {"n13": int(len(y)), "se13_placebo": se, "power13_true0": C.power_tost(se, 0.0), "power13_true0.01": C.power_tost(se, 0.01),
                  "n60": int(len(yp)), "se60_placebo": sep, "power60_true0": C.power_tost(sep, 0.0), "power60_true0.01": C.power_tost(sep, 0.01),
                  "se13_R_placebo": ser, "power13_R_true0": C.power_tost(ser, 0.0, C.TOST_R), "power13_R_true0.01": C.power_tost(ser, 0.01, C.TOST_R),
                  "se60_R_placebo": sepr, "power60_R_true0": C.power_tost(sepr, 0.0, C.TOST_R), "power60_R_true0.01": C.power_tost(sepr, 0.01, C.TOST_R)}
    return out


def g_erfc(T: pl.DataFrame, by: dict) -> tuple[dict, pl.DataFrame]:
    ref = pl.read_parquet(C.V1C / "er_fund.parquet").select("symbol", "sleeve", "entry_ms", "F_R")
    X = T.join(ref, on=["symbol", "sleeve", "entry_ms"], how="left")
    X = D.fc_inputs(X, by)
    ok = X["fc"].is_finite() & X["flat"].is_finite()
    cnt = {}
    for g in ("IS", "HO"):
        x = X.filter(pl.col("seg") == g)
        o = (x["fc"].is_finite() & x["flat"].is_finite())
        cnt[g] = {"trades": x.height, "usable": int(o.sum()), "no_rate7": int((~x["rbar7"].is_finite()).sum()), "no_interval": int((~x["interval_h"].is_finite()).sum()),
                  "no_hold_hist": int((~x["hold_med"].is_finite()).sum()), "no_flat_hist": int((~x["flat"].is_finite()).sum()),
                  "weeks": int(x.filter(o)["week"].n_unique()), "longs": int(x.filter(o & (pl.col("side") == 1)).height),
                  "interval_h": {str(k): int(v) for k, v in zip(*np.unique(x.filter(o)["interval_h"].to_numpy(), return_counts=True), strict=True)},
                  "hold_med_h": {"min": float(x.filter(o)["hold_med"].min()), "median": float(x.filter(o)["hold_med"].median()), "max": float(x.filter(o)["hold_med"].max())},
                  "n7_median": float(x.filter(o)["n7"].median())}
    first = X.filter(ok).sort("entry_ms")["entry_ms"][0] if ok.any() else None
    return {"counts": cnt, "first_usable_entry": C.iso(first), "rule": {"fc_days": C.FC_DAYS, "hist_days": C.HIST_DAYS, "min_hist": C.MIN_HIST}}, X


def pilots_erfc(X: pl.DataFrame, by: dict) -> dict:
    """Placebo (never the target): PF_R over (entry - hold, entry] against forecast and flat formed at entry - hold."""
    P = D.placebo_target(X.drop("rbar7", "n7", "interval_h", "hold_med", "n_hold", "flat", "n_flat", "fc", "fc_base"), by)
    P = D.fc_inputs(P, by, t_col="t0_placebo")
    out = {}
    for i, g in enumerate(("IS", "HO")):
        x = P.filter((pl.col("seg") == g) & pl.col("fc").is_finite() & pl.col("flat").is_finite())
        lf = np.abs(x["PF_R"].to_numpy() - x["flat"].to_numpy())
        lc = np.abs(x["PF_R"].to_numpy() - x["fc"].to_numpy())
        r = C.mae_compare(lf, lc, x["week"].to_numpy(), seed=C.SEED + 950 + i)
        se = r.get("ratio_boot_sd")
        out[g] = {"n": r["n"], "ratio_se_placebo": se, "power_at_0.15": C.power_ratio(se, 0.15), "power_at_0.20": C.power_ratio(se, 0.20),
                  "power_at_0.30": C.power_ratio(se, 0.30)}
    return out


def run_all() -> dict:
    C.log("premise start")
    res: dict = {"version": C.VERSION, "as_of": C.AS_OF, "run_at": datetime.now(UTC).isoformat()}
    res["a_sample"] = a_sample()
    C.log("sample", res["a_sample"]["counts_ok"], res["a_sample"]["rewalk_ok"], res["a_sample"]["d_kill_1_ok"])
    T = D.trades()
    by = D.funding_symbols(sorted(T["symbol"].unique().to_list()))
    res["b_v1ccost"] = b_v1ccost(by)
    C.log("v1ccost", res["b_v1ccost"]["F_R_equal"], res["b_v1ccost"]["d_fund_base"]["equal"])
    res["c_mechanics"] = c_mechanics()
    res["c_sigma"] = sigma_check(T)
    have = D.binance_symbols()
    ul = C.universe_l()
    bin_syms = [s for s in ul if s in have]
    ends = {s: D.BinanceMinutes(s).last_ts() for s in bin_syms}
    bin_end = min(v for v in ends.values() if v is not None) + C.MIN       # every coin has its minute at T < bin_end
    res["d_binance"] = {"universe_l": list(ul), "with_binance": bin_syms, "missing": [s for s in ul if s not in have],
                        "last_kline_open": {s: C.iso(v) for s, v in ends.items()}, "common_end": C.iso(bin_end)}
    offs = (-C.LAG_PRIMARY, C.LAG_PRIMARY, *C.LAG_ARMS, C.LAG_PAPER)
    L = D.lag_table(T, offs, real_posts=res["c_mechanics"]["posts"])
    res["d_counts"] = lag_counts(L)
    res["e_proxy"] = proxy_checks(bin_syms, bin_end)
    C.log("proxy", res["e_proxy"]["pass"])
    res["f_sanity"] = sanity(L)
    res["h_pilot_lat"] = pilots_lat(L)
    gi, X = g_erfc(T, by)
    res["g_erfc"] = gi
    res["h_pilot_erfc"] = pilots_erfc(X, by)
    gates = {"trade_counts": res["a_sample"]["counts_ok"], "rewalk_3_symbols": res["a_sample"]["rewalk_ok"], "d_kill_1": res["a_sample"]["d_kill_1_ok"],
             "F_R_rebuild": res["b_v1ccost"]["F_R_equal"], "v1ccost_means": res["b_v1ccost"]["means_ok"], "d_fund_base": res["b_v1ccost"]["d_fund_base"]["equal"],
             "d_v1c_fwdfund_read": res["b_v1ccost"]["d_v1c_fwdfund"]["match"], "costsess_posting": res["c_mechanics"]["costsess_ok"],
             "lag_primary": res["c_mechanics"]["lag_primary_ok"], "sigma_from_stop": res["c_sigma"]["ok"], "proxy": res["e_proxy"]["pass"],
             "sigma_finite": all(res["f_sanity"][g]["sigma4_finite"] for g in ("IS", "HO")),
             "min_counts": res["d_counts"]["IS"][f"bin_{C.LAG_PRIMARY}"] >= MIN_IS and res["d_counts"]["HO"][f"bin_{C.LAG_PRIMARY}"] >= MIN_HO}
    res["gates"] = gates
    res["all_pass"] = all(gates.values())
    res["bin_end_ms"] = bin_end
    C.save("premise.json", res)
    C.log("premise done all_pass", res["all_pass"], {k: v for k, v in gates.items() if not v})
    return res


if __name__ == "__main__":
    r = run_all()
    slim = {k: r[k] for k in ("gates", "all_pass", "d_counts", "e_proxy", "f_sanity", "h_pilot_lat", "g_erfc", "h_pilot_erfc")}
    print(json.dumps(C.jsonable(slim), indent=1)[:12000])
    sys.exit(0)
