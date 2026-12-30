"""DBTFUND premise step D-DBTFUND-P (charter v3 PS-1 / RB-1; before registration). Reproductions, Deribit data QA,
counts, synthetic metric checks, pilot powers and code pins only: no statistic on any DBTFUND target.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name dbtfund --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dbtfund.premise [parts]

parts: repro (a), qa (b), synth (d), pilot (e), pins (f), merge. Each writes data/research/dbtfund/premise_<part>.json;
merge writes premise.json (all_pass = every check of every part).
"""

from __future__ import annotations

import gc
import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

PARTS = ("repro", "qa", "synth", "pilot", "pins")
RNG = np.random.default_rng(C.SEED)


def _close(a, b, tol=1e-9) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _save(part: str, checks: dict, info: dict) -> dict:
    out = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": all(checks.values()), **info}
    C.save(f"premise_{part}.json", out)
    C.log(part, "all_pass", out["all_pass"], {k: v for k, v in checks.items() if not v})
    return out


# ================================================================================================ (a) reproductions (RB-1)
def part_repro() -> dict:
    """H-FCAP-2 (fcap2.walk on FCAP's f2_panel; 3 perps rebuilt with perp_features), H-REP-FCAP-BN (repl.fcapbn.walk on
    REPL's Binance panel; origin_d's DM = walk's DM), H-REP-FREAD-BN and H-AUD-FREAD (READAUD's frozen test on their
    stored origins): every published number, exact."""
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import fcap2 as F2
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl import fcapbn as FB

    checks, info = {}, {}
    P = pl.read_parquet(FCC.out("f2_panel.parquet"))
    r = F2.walk(P, True)
    pub = FCC.load("fcap2.json")["primary"]
    rep = {}
    for s in ("llm_in_sample", "clean_holdout"):
        g, p = r[s], pub[s]
        ok = _close(g["brier_model"], p["brier_model"]) and _close(g["brier_markov"], p["brier_markov"]) and _close(g["dm"]["t_hln"], p["dm"]["t_hln"], 1e-6) \
            and g["perp_origins"] == p["perp_origins"]
        rep[s] = {"brier_model": g["brier_model"], "brier_markov": g["brier_markov"], "t_hln": g["dm"]["t_hln"], "perp_origins": g["perp_origins"],
                  "published": {"brier_model": p["brier_model"], "brier_markov": p["brier_markov"], "t_hln": p["dm"]["t_hln"]}, "pass": bool(ok)}
        checks[f"H-FCAP-2 walk {s} exact"] = ok
    info["H-FCAP-2"] = rep
    reb = {}
    for sym in ("ARBUSDT", "WIFUSDT", "ONDOUSDT"):
        a = F2.perp_features(sym).sort("t")
        b = P.filter(pl.col("sym") == sym).sort("t")
        cols = ["t", "pct", "pct_fut", "dpct24", "dloi24", "r24z", "tsign"]
        same = a.height == b.height and all(np.allclose(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True, rtol=0, atol=1e-12) for c in cols)
        reb[sym] = {"rows": a.height, "cached": b.height, "pass": bool(same)}
        checks[f"H-FCAP-2 f2_panel rebuild {sym}"] = same
    info["H-FCAP-2_rebuild"] = reb
    del P
    gc.collect()

    Pb = pl.read_parquet(C.ROOT / "data" / "research" / "repl" / "fcap_panel_bn.parquet")
    pubb = json.loads((C.ROOT / "data" / "research" / "repl" / "fcap.json").read_text(encoding="utf-8"))
    rb = FB.walk(Pb, True)
    rep = {}
    for s in ("llm_in_sample", "clean_holdout"):
        g, p = rb[s], pubb["primary"][s]
        ok = _close(g["brier_model"], p["brier_model"]) and _close(g["brier_markov"], p["brier_markov"]) and _close(g["dm"]["t_hln"], p["dm"]["t_hln"], 1e-6)
        rep[s] = {"brier_model": g["brier_model"], "brier_markov": g["brier_markov"], "t_hln": g["dm"]["t_hln"], "mean_d": g["dm"]["mean_d"],
                  "published_t_hln": p["dm"]["t_hln"], "pass": bool(ok)}
        checks[f"H-REP-FCAP-BN walk {s} exact"] = ok
    # this module's origin_d (used for the week bootstrap) against walk's own DM on the Binance panel, both segments
    od = D.origin_d(Pb, FB.REFITS, FB.IS, FB.HO)
    for s, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        x = od.filter(pl.col("seg") == lab)
        dm = C_dm(x["d"].to_numpy())
        ok = _close(dm["t_hln"], rb[s]["dm"]["t_hln"], 1e-9) and dm["n"] == rb[s]["dm"]["n"]
        rep[f"origin_d_{lab}"] = {"t_hln": dm["t_hln"], "walk_t_hln": rb[s]["dm"]["t_hln"], "n": dm["n"], "pass": bool(ok)}
        checks[f"origin_d DM = walk DM (Binance {lab})"] = ok
    rep["week_boot_IS_descriptive"] = C.week_boot(od.filter(pl.col("seg") == "IS")["d"].to_numpy(), od.filter(pl.col("seg") == "IS")["t"].to_numpy())
    rep["week_boot_HO_descriptive"] = C.week_boot(od.filter(pl.col("seg") == "HO")["d"].to_numpy(), od.filter(pl.col("seg") == "HO")["t"].to_numpy())
    info["H-REP-FCAP-BN"] = rep
    del Pb, od
    gc.collect()

    for name, path, pubp in (("H-REP-FREAD-BN", "repl2b/fread_bn_origins.parquet", "repl2b/res_fread_bn.json"),
                             ("H-AUD-FREAD", "readaud/fread_origins.parquet", "readaud/fread.json")):
        df = pl.read_parquet(C.ROOT / "data" / "research" / path)
        pj = json.loads((C.ROOT / "data" / "research" / pubp).read_text(encoding="utf-8"))
        el = F.eligible(df)
        rep = {}
        for arm in ("7D_LAST", "24H_LAST"):
            for sg in ("IS", "HO"):
                y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
                t = F.test_median(y, g)
                p = pj[arm][sg]
                ok = t["n"] == p["n"] and abs(t["median"] - p["median"]) < 1e-12 and abs(t["p_reg"] - p["p_reg"]) < 1e-12
                rep[f"{arm}_{sg}"] = {"n": t["n"], "median": t["median"], "p_reg": t["p_reg"], "pub_median": p["median"], "pass": bool(ok)}
                checks[f"{name} {arm} {sg} exact"] = ok
        info[name] = rep
        del df, el
        gc.collect()
    return _save("repro", checks, info)


def C_dm(d: np.ndarray) -> dict:
    from ai_trader.research.life.common import dm

    return dm(np.asarray(d, float), C.DM_LAG)


# ================================================================================================ (b) Deribit QA and counts
def part_qa() -> dict:
    """D-DBT-FUND-QA re-measured on the registered cut, the 8h values built, PIT timing, the desk comparator
    (desk/xs.py funding_stats on the 8h series), feature availability and counts (no outcome is computed)."""
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import fread as F

    lk = D.lake()
    checks, info = {}, {"as_of": C.AS_OF.isoformat(), "t_end": C.iso(C.T_END), "entities": {}}
    series = {}
    for ent in C.ENTS:
        e = {}
        t1, v1 = D.funding_1h(ent, lk=lk)
        t8, v8 = D.funding_1h(ent, series="perp_funding_8h", lk=lk)
        d1 = lk.read_asof("alt_series", C.AS_OF, symbols=[ent], filters={"source": "deribit", "series_id": "perp_funding_1h"}, columns=["event_ts", "known_ts"])
        d1 = d1.filter(pl.col("known_ts") < C.AS_OF)
        lag = (d1["known_ts"].dt.epoch("ms") - d1["event_ts"].dt.epoch("ms")).to_numpy() / 1000.0
        grid = np.arange(t1.min(), t1.max() + 1, C.H1)
        e["1h"] = {"rows": int(len(t1)), "first": C.iso(t1.min()), "last": C.iso(t1.max()), "missing_hours": int(len(grid) - len(np.unique(t1))),
                   "nan": int((~np.isfinite(v1)).sum()), "zero_share": float(np.mean(v1 == 0)), "pos_share": float(np.mean(v1 > 0)),
                   "known_minus_event_s": {"min": float(lag.min()), "p50": float(np.median(lag)), "max": float(lag.max())},
                   "duplicates_dropped": int(d1.height - len(t1))}
        # D-DBT-FUND-QA: the lake's 8h series against the 1h sums
        r8 = C.rolling8_from_1h(t1, v1, t8, range(0, 8))
        ok = np.isfinite(r8) & np.isfinite(v8)
        eq = np.abs(r8[ok] - v8[ok]) <= 1e-12 * np.maximum(np.maximum(np.abs(v8[ok]), np.abs(r8[ok])), 1e-12)
        e["lake_8h_vs_1h_sum"] = {"rows": int(ok.sum()), "equal_share": float(eq.mean()), "corr": float(np.corrcoef(r8[ok], v8[ok])[0, 1]),
                                  "median_abs_diff": float(np.median(np.abs(r8[ok] - v8[ok]))), "median_abs_level": float(np.median(np.abs(v8[ok])))}
        T, F8, cnt = C.build_f8(t1, v1, C.T_END)
        e["f8"] = cnt | {"first": C.iso(T[0]), "last": C.iso(T[-1]), "zero_share": float(np.mean(F8 == 0)), "pos_share": float(np.mean(F8 > 0)),
                         "ann_mean": float(F8.mean() * 3 * 365), "median_abs": float(np.median(np.abs(F8)))}
        # F8(T) against the lake's 8h figure stamped T - 1 h (the same 8 prints)
        m8 = dict(zip(t8.tolist(), v8.tolist(), strict=True))
        lk8 = np.array([m8.get(int(x) - C.H1, np.nan) for x in T])
        k = np.isfinite(lk8)
        e["f8_vs_lake_8h_at_T_minus_1h"] = {"n": int(k.sum()), "corr": float(np.corrcoef(F8[k], lk8[k])[0, 1]),
                                           "equal_share": float(np.mean(np.abs(F8[k] - lk8[k]) <= 1e-12 * np.maximum(np.abs(lk8[k]), 1e-12)))}
        checks[f"{ent} f8 reaches T_END"] = int(T[-1]) == C.T_END
        checks[f"{ent} 1h missing hours < 0.1 %"] = e["1h"]["missing_hours"] < 0.001 * len(grid)
        checks[f"{ent} 1h known within 1 h + 60 s of event"] = float(lag.max()) <= 3660.0 and float(lag.min()) >= 3600.0
        checks[f"{ent} 8h identity re-measured (corr > 0.99)"] = e["lake_8h_vs_1h_sum"]["corr"] > 0.99
        # FCAP pin rule as coded (r8 == 0.0001 on every print in the last 24 h) and the dead-zone analogue (F8 == 0), counts
        on = np.arange(len(T))
        pin = np.array([bool(np.all(np.abs(F8[max(0, i - 2):i + 1] - 0.0001) <= 1e-12)) for i in on])
        zero = np.array([i >= 2 and bool(np.all(F8[i - 2:i + 1] == 0)) for i in on])
        e["pin_rule_marks"] = int(pin.sum())
        e["zero_24h_states_descriptive"] = int(zero.sum())
        checks[f"{ent} FCAP pin rule marks nothing"] = int(pin.sum()) == 0
        series[ent] = (T, F8)
        b = D.deribit_bars(ent, lk=lk)
        e["deribit_1h_bars"] = {"rows": b.height, "first": C.iso(b["ts"].min()), "last": C.iso(b["ts"].max())}
        e["inputs"] = D.write_inputs(ent, T, F8, C.T_END, px=b)
        info["entities"][ent] = e
    info["oi"] = "no Deribit open interest in the lake: the OI terms are constant (dropped)"
    # desk comparator: live funding_stats on the 8h series = READAUD's origin features (pct, last, interval, n)
    rows = []
    for ent in C.ENTS:
        T, F8 = series[ent]
        o = F.origins(T)
        for i in RNG.choice(o, 3, replace=False):
            f = F.origin_features(T, F8, np.array([i]))
            t = datetime.fromtimestamp(T[i] / 1000, UTC)
            hist = pl.DataFrame({"event_ts": pl.Series(T, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")),
                                 "known_ts": pl.Series(T, dtype=pl.Int64).cast(pl.Datetime("ms", "UTC")), "rate": F8})
            live = X.funding_stats(hist, t)
            ok = (abs(live["pct"] - f["pct"][0]) < 1e-9 and abs(live["last"] - f["last"][0]) < 1e-15 and abs(live["interval_h"] - f["interval_h"][0]) < 1e-9
                  and abs(live["ann_pct_last"] - X.annualise(f["last"][0], f["interval_h"][0])) <= 0.05 + 1e-9 and live["n"] == f["n"][0])
            rows.append({"ent": ent, "t": t.isoformat(), "ok": bool(ok), "pct": live["pct"], "interval_h": live["interval_h"], "ann_pct_last": live["ann_pct_last"]})
    checks["desk funding_stats = origin features on the 8h series (6 origins)"] = all(x["ok"] for x in rows)
    info["funding_stats"] = rows
    # counts: FREAD origins / extremes (no outcome), FCAP panel rows per segment (features only)
    _, cnt = D.fread_origins(series, counts_only=True)
    info["fread_counts"] = cnt
    P = D.fcap_panel()
    seg = C.fcap_segment(P["t"].to_numpy())
    P = P.with_columns(pl.Series("seg", seg))
    info["fcap_counts"] = {s: {e: int(P.filter((pl.col("seg") == s) & (pl.col("sym") == e)).height) for e in C.ENTS} for s in ("IS", "HO")}
    info["fcap_counts"]["first_origin"] = C.iso(P["t"].min())
    info["fcap_counts"]["in_side_now_share"] = {s: {"bottom": float((P.filter(pl.col("seg") == s)["pct"] <= 0.10).mean()),
                                                    "top": float((P.filter(pl.col("seg") == s)["pct"] >= 0.90).mean())} for s in ("IS", "HO")}
    info["fcap_counts"]["pinned_share"] = float(P["pinned"].mean())
    tr0 = P.filter(pl.col("t") + 72 * C.H1 <= C.REFITS[0]).height
    info["fcap_counts"]["train_rows_first_refit"] = tr0
    checks["FCAP first refit has >= 500 training rows"] = tr0 >= 500
    checks["FCAP HO rows >= 400 per coin"] = all(info["fcap_counts"]["HO"][e] >= 400 for e in C.ENTS)
    checks["FREAD extremes >= 30 per segment"] = all(cnt["extreme"][s] >= 30 for s in ("IS", "HO"))
    Ppx = D.fcap_panel(by1h=D.IN_BARS_PX)
    info["fcap_price_arm_rows"] = {"rows": Ppx.height, "last": C.iso(Ppx["t"].max()) if Ppx.height else None}
    return _save("qa", checks, info)


# ================================================================================================ (d) synthetic metric checks
def _synthetic_1h(seed: int, n_days: int = 900, start: int = C.ms(2019, 6, 1)) -> tuple[np.ndarray, np.ndarray]:
    """An AR(1) hourly interest series with a dead zone at 0 (Deribit-like), for the mechanics only."""
    rng = np.random.default_rng(seed)
    n = n_days * 24
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.995 * x[i - 1] + rng.normal(0, 2e-7)
    v = np.where(np.abs(x) < 5e-7, 0.0, x) + 1e-6
    return start + np.arange(n, dtype=np.int64) * C.H1, v


def part_synth() -> dict:
    from ai_trader.research.readaud import fread as F

    checks, info = {}, {}
    # build_f8 on a toy series with one missing hour
    t1 = np.arange(0, 48) * C.H1 + C.ms(2026, 1, 1)
    v1 = np.arange(48, dtype=float)
    T, F8, cnt = C.build_f8(t1, v1)
    checks["f8 = sum of the 8 prints before T"] = bool(T[0] == C.ms(2026, 1, 1, 8) and F8[0] == sum(range(8)) and F8[1] == sum(range(8, 16)))
    t1b, v1b = np.delete(t1, 10), np.delete(v1, 10)
    T2, F2_, cnt2 = C.build_f8(t1b, v1b)
    checks["f8 drops a window with a missing print"] = bool(C.ms(2026, 1, 1, 16) not in T2.tolist() and cnt2["dropped_grid"] == 1)
    checks["f8 respects t_end"] = bool(C.build_f8(t1, v1, C.ms(2026, 1, 1, 8))[0].tolist() == [C.ms(2026, 1, 1, 8)])
    # verdict rules on extremes
    checks["fcap_part empty"] = not C.fcap_part({"p_gt": None}, {"mean": None, "p_gt": None, "ub95": None})["pass"]
    checks["fcap_part pass"] = C.fcap_part({"p_gt": 0.01}, {"mean": 0.001, "p_gt": 0.02, "ub95": 0.002})["pass"]
    checks["fcap_part decisive = max"] = not C.fcap_part({"p_gt": 0.08}, {"mean": 0.001, "p_gt": 0.001, "ub95": 0.002})["pass"]
    checks["fcap_part contra"] = C.fcap_part({"p_gt": 0.99}, {"mean": -0.01, "p_gt": 0.99, "ub95": -0.001})["contra"]
    checks["fread_part -inf median"] = C.fread_part({"n": 40, "median": -np.inf, "p_reg": 0.001, "lb95": -np.inf})["pass"]
    checks["fread_part < 30 origins neither"] = not any(C.fread_part({"n": 29, "median": -3.0, "p_reg": 0.001, "lb95": 0.0}).get(k) for k in ("pass", "contra"))
    checks["fread_part contra"] = C.fread_part({"n": 40, "median": 0.0, "p_reg": 0.9, "lb95": -0.1})["contra"]
    wb = C.week_boot(np.zeros(50), C.ms(2026, 1, 5) + np.arange(50) * C.H8)
    checks["week_boot zero variance"] = wb["mean"] == 0.0 and wb["p_gt"] == 1.0
    checks["week_boot empty"] = C.week_boot(np.array([]), np.array([], np.int64))["p_gt"] is None
    checks["std rule"] = C.std_verdict(True, False, False, False) == ("supports", "inconclusive", "inconclusive") and \
        C.std_verdict(False, False, True, False)[1] == "inconclusive" and C.std_verdict(True, False, False, True)[2] == "contradicts"
    # end-to-end on a synthetic Deribit-like series: panel, walk, origin_d (DM equality), FREAD origins / test
    syn = {}
    for k, ent in enumerate(C.ENTS):
        t1, v1 = _synthetic_1h(C.SEED + k)
        T, F8, _ = C.build_f8(t1, v1)
        syn[ent] = (T, F8)
        D.write_inputs(ent, T, F8, int(T[-1]), fund_dir=C.OUT / "synth" / "funding", bars_dir=C.OUT / "synth" / "bars")
    keep = D._patch(C.OUT / "synth" / "funding", C.OUT / "synth" / "bars", [C.ms(2020, 1, 1), C.ms(2020, 7, 1)], (C.ms(2020, 1, 1), C.ms(2020, 6, 27)),
                    (C.ms(2020, 7, 1), C.ms(2021, 1, 1)))
    try:
        from ai_trader.research.fcap import fcap2 as F2

        P = pl.concat([F2.perp_features(e) for e in C.ENTS]).sort("t", "sym")
        w = F2.walk(P, True)
    finally:
        D._unpatch(keep)
    od = D.origin_d(P, [C.ms(2020, 1, 1), C.ms(2020, 7, 1)], (C.ms(2020, 1, 1), C.ms(2020, 6, 27)), (C.ms(2020, 7, 1), C.ms(2021, 1, 1)))
    for s, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        dm = C_dm(od.filter(pl.col("seg") == lab)["d"].to_numpy())
        checks[f"synthetic origin_d DM = walk DM ({lab})"] = _close(dm["t_hln"], w[s]["dm"]["t_hln"], 1e-9)
    xcols = P.select("r24z", "tsign", "dloi24").to_numpy()
    checks["synthetic: r24z / tsign / OI constant (dropped)"] = bool(np.all(np.nan_to_num(xcols) == 0))
    info["synthetic_fcap_rows"] = P.height
    df, _ = D.fread_origins(syn, seg_fn=lambda t: np.where(np.asarray(t) < C.ms(2020, 12, 1), "IS", "HO"))
    el = F.eligible(df)
    checks["synthetic FREAD: every eligible origin has interval 8 h and 21 settlements"] = bool(el.height > 0 and (el["interval_h"] == 8).all() and (el["n7_exp"] == 21).all())
    info["synthetic_fread_eligible"] = el.height
    return _save("synth", checks, info)


# ================================================================================================ (e) pilot powers
def part_pilot() -> dict:
    """Pilot SEs of the registered estimators on seen parent data (disclosed): REP-FCAP-DBT's week-bootstrap / DM SE on
    Bybit BTCUSDT + ETHUSDT lake funding (FUNDR's L20, the F1 parent sample) through the same funding-only pipeline and
    segments (refits from 2021-01-01, Bybit's 8h funding starts 2020-03-25); REP-FREAD-DBT's SE of the median on READAUD's
    stored BTCUSDT / ETHUSDT origins (H-AUD-FREAD's sample), scaled to the Deribit extreme counts."""
    from ai_trader.research.readaud import fread as F

    checks, info = {}, {}
    lk = D.lake()
    pdir_f, pdir_b = C.OUT / "pilot" / "funding", C.OUT / "pilot" / "bars"
    syms = ("BTCUSDT", "ETHUSDT")
    for s in syms:
        f = lk.read_asof("funding", C.AS_OF, symbols=[s], filters={"venue": "bybit"}, columns=["event_ts", "rate", "known_ts"]).filter(pl.col("known_ts") < C.AS_OF)
        f = f.sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
        T = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        R = f["rate"].cast(pl.Float64).to_numpy()
        k = T <= C.T_END
        info.setdefault("pilot_inputs", {})[s] = D.write_inputs(s, T[k], R[k], C.T_END, fund_dir=pdir_f, bars_dir=pdir_b)
    refits = [r for r in C.REFITS if r >= C.ms(2021, 1, 1)]
    is_win = (C.ms(2021, 1, 1), C.FCAP_IS[1])
    keep = D._patch(pdir_f, pdir_b, refits, is_win, C.FCAP_HO)
    try:
        from ai_trader.research.fcap import fcap2 as F2

        P = pl.concat([F2.perp_features(s) for s in syms]).sort("t", "sym")
        w = F2.walk(P, True)
    finally:
        D._unpatch(keep)
    od = D.origin_d(P, refits, is_win, C.FCAP_HO)
    fc = {}
    for s, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        x = od.filter(pl.col("seg") == lab)
        wb = C.week_boot(x["d"].to_numpy(), x["t"].to_numpy())
        dm = C_dm(x["d"].to_numpy())
        fc[lab] = {"origins": wb["n"], "weeks": wb.get("weeks"), "mean_d": wb["mean"], "se_boot": wb.get("se"), "se_dm": dm.get("se"),
                   "brier_markov": w[s]["brier_markov"], "brier_model": w[s]["brier_model"], "skill": 1 - w[s]["brier_model"] / w[s]["brier_markov"]}
    info["fcap_pilot_bybit_btc_eth"] = fc
    # effects: the pilot's IS mean and H-REP-FCAP-BN's HO skill (1.05 %) at the pilot's Markov Brier
    deff = {"pilot_IS_mean": fc["IS"]["mean_d"], "bn_ho_skill_1.05pct": 0.0105 * fc["HO"]["brier_markov"], "half_pilot": 0.5 * fc["IS"]["mean_d"]}
    pw = {}
    for nm, dl in deff.items():
        se_is = max(fc["IS"]["se_boot"] or 0, fc["IS"]["se_dm"] or 0)
        se_ho = max(fc["HO"]["se_boot"] or 0, fc["HO"]["se_dm"] or 0)
        pi, ph = C.power_one_sided(dl, se_is), C.power_one_sided(dl, se_ho)
        pw[nm] = {"delta": dl, "power_IS": pi, "power_HO": ph, "power_both": pi * ph}
    info["fcap_power"] = pw
    del P, od
    gc.collect()
    # FREAD: READAUD's BTCUSDT / ETHUSDT eligible origins (seen); SE of the median from the week bootstrap
    from ai_trader.research.readaud import common as RC

    df = pl.read_parquet(C.ROOT / "data" / "research" / "readaud" / "fread_origins.parquet").filter(pl.col("symbol").is_in(list(syms)))
    el = F.eligible(df)
    qa = C.load("premise_qa.json")
    fr = {}
    for sg in ("IS", "HO"):
        y, g = F.arm_values(el.filter(pl.col("seg") == sg), "7D_LAST")
        if len(y) >= 30:
            dr = RC.boot_median(y, g, B=1000)
            fin = dr[np.isfinite(dr)]
            fr[sg] = {"n": int(len(y)), "median": float(np.median(y)), "se_median": float(np.std(fin, ddof=1)) if len(fin) > 2 else None,
                      "share_nonpositive": float(np.mean(~np.isfinite(y)))}
        else:
            fr[sg] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None, "se_median": None}
    info["fread_pilot_bybit_btc_eth"] = fr
    n_dbt = qa["fread_counts"]["extreme"]
    pwf = {}
    se_is = fr["IS"].get("se_median")
    se_ho = fr["HO"].get("se_median") or se_is
    for ratio in (0.3, 0.5, 0.65):
        dl = math.log(0.8) - math.log(ratio)
        s_is = se_is * math.sqrt(max(fr["IS"]["n"], 1) / max(n_dbt["IS"], 1)) if se_is else None
        s_ho = se_ho * math.sqrt(max(fr["HO"]["n"] if fr["HO"].get("se_median") else fr["IS"]["n"], 1) / max(n_dbt["HO"], 1)) if se_ho else None
        pi = C.power_one_sided(dl, s_is) if s_is else float("nan")
        ph = C.power_one_sided(dl, s_ho) if s_ho else float("nan")
        pwf[f"ratio_{ratio}"] = {"delta_ln": dl, "se_IS": s_is, "se_HO": s_ho, "power_IS": pi, "power_HO": ph, "power_both": pi * ph}
    info["fread_power"] = pwf
    checks["pilot SEs finite"] = all(fc[s]["se_boot"] and fc[s]["se_dm"] for s in ("IS", "HO")) and se_is is not None
    return _save("pilot", checks, info)


# ================================================================================================ (f) code pins
def pins() -> dict:
    from ai_trader.research.fcap import fcap2 as F2
    from ai_trader.research.fundr import data as FD
    from ai_trader.research.life import common as LC
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl2b import freadbn as FB

    fns = {"fcap2.bars4h": F2.bars4h, "fcap2.perp_features": F2.perp_features, "fcap2.design": F2.design, "fcap2.walk": F2.walk,
           "fundr.r8_series": FD.r8_series, "fundr.latest_known": FD.latest_known, "fundr.window_mean": FD.window_mean, "fundr.trailing_pct": FD.trailing_pct,
           "life.dm": LC.dm, "life.nw_lrv": LC.nw_lrv, "readaud.origins": F.origins, "readaud.origin_features": F.origin_features,
           "readaud.eligible": F.eligible, "readaud.arm_values": F.arm_values, "readaud.test_median": F.test_median, "readaud.log_ratio": F.log_ratio,
           "readaud.boot_median": RC.boot_median, "readaud.p_le": RC.p_le, "readaud.p_ge": RC.p_ge, "readaud.iso_week": RC.iso_week,
           "freadbn.week_sign_p": FB.week_sign_p,
           "dbtfund.build_f8": C.build_f8, "dbtfund.fcap_segment": C.fcap_segment, "dbtfund.fread_segment": C.fread_segment, "dbtfund.week_boot": C.week_boot,
           "dbtfund.fcap_part": C.fcap_part, "dbtfund.fread_part": C.fread_part, "dbtfund.one_read_verdict": C.one_read_verdict,
           "dbtfund.funding_1h": D.funding_1h, "dbtfund.write_inputs": D.write_inputs, "dbtfund._patch": D._patch, "dbtfund.origin_d": D.origin_d,
           "dbtfund.fread_origins": D.fread_origins, "dbtfund.fread_test": D.fread_test}
    return {k: C.src_sha(f) for k, f in fns.items()} | {"readaud.constants": f"THR={F.THR};B={F.B_BOOT};HI={F.DECILE_HI};LO={F.DECILE_LO};SEED={RC.SEED}",
                                                        "fcap2.constants": f"HZ={F2.HZ};FEATS={','.join(F2.FEATS)}"}


def part_pins() -> dict:
    from . import later as L

    now = pins()
    diff = sorted(k for k in set(now) | set(L.PINS) if now.get(k) != L.PINS.get(k))
    return _save("pins", {"later.PINS equal the code at the premise": not diff}, {"pins": now, "diff": diff})


def merge() -> dict:
    parts = {p: C.load(f"premise_{p}.json") for p in PARTS}
    checks = {f"{p}.{k}": v for p, x in parts.items() for k, v in x["checks"].items()}
    out = {"all_pass": all(checks.values()), "checks": checks, "parts": list(PARTS), "as_of": C.AS_OF.isoformat(), "t_end": C.iso(C.T_END)}
    C.save("premise.json", out)
    C.log("premise all_pass", out["all_pass"])
    return out


FN = {"repro": part_repro, "qa": part_qa, "synth": part_synth, "pilot": part_pilot, "pins": part_pins, "merge": merge}

if __name__ == "__main__":
    for p in sys.argv[1:] or [*PARTS, "merge"]:
        FN[p]()
        gc.collect()
