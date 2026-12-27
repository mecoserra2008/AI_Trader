"""O6FOMC analysis: event premium, payer, payment, monetisations, perp context, BH, DSR, section-3a book test, verdicts.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.analyse
      -> data/research/o6fomc/results.json

Event-date unit: per scheduled FOMC date the mean over the coins available (BTC alone before 2024-12). NW HAC lag 1,
one-sided; Student-t location MLE as the house-rule sign check (block O6FOMC COMMON DEFINITIONS).
"""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.o6fomc import events as EV
from ai_trader.research.optw2 import stats as ST
from ai_trader.research.optw3 import common as CM

COINS = ("BTC", "ETH")
N_PRIOR = 1140
TICK0 = date(2024, 11, 21)
LAG = 1
MODES = ("hier", "hier240", "model", "model14")


# ====================================================================== statistics
def tloc(x: np.ndarray) -> dict:
    from scipy import stats as sps

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5 or np.std(x) == 0:
        return {"loc": float("nan"), "df": float("nan")}
    df, loc, sc = sps.t.fit(x)
    if df < 2.1:
        df, loc, sc = 2.1, *sps.t.fit(x, f0=2.1)[1:]
    return {"loc": float(loc), "df": float(df), "scale": float(sc)}


def winsor_mean(x: np.ndarray, q: float = 0.05) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    lo, hi = np.quantile(x, [q, 1 - q])
    return float(np.clip(x, lo, hi).mean())


def seg_stats(series: dict) -> dict:
    """series {date: value} -> {IS, HO} with n, mean, NW t (lag 1), p (> 0), p_neg, sd, median, winsorised mean, t location."""
    out = {}
    for s in ("IS", "HO"):
        ks = sorted(k for k in series if EV.seg(k) == s and series[k] is not None and np.isfinite(series[k]))
        v = np.array([series[k] for k in ks], float)
        if len(v) == 0:
            out[s] = {"n": 0, "mean": float("nan"), "t": float("nan"), "p": float("nan"), "p_neg": float("nan")}
            continue
        r = ST.nw_mean(v, LAG) if len(v) >= 5 else {"mean": float(v.mean()), "t": float("nan")}
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        t_simple = float(v.mean() / (sd / math.sqrt(len(v)))) if len(v) > 1 and sd > 0 else float("nan")
        t = r["t"] if np.isfinite(r.get("t", np.nan)) else t_simple
        out[s] = {"n": len(v), "mean": float(v.mean()), "t": float(t), "p": ST.p_one(t), "p_neg": ST.p_one(t, "lt"), "sd": sd,
                  "median": float(np.median(v)), "wmean": winsor_mean(v), "share_pos": float(np.mean(v > 0)), **{"tloc_" + k: x for k, x in tloc(v).items()},
                  "mde80": float(2.49 * sd / math.sqrt(len(v))) if len(v) > 1 else float("nan")}
    return out


def pricing_verdict(st: dict, direction: int = 1) -> dict:
    i, h = st["IS"], st["HO"]
    if not np.isfinite(i.get("mean", np.nan)):
        return {"verdict": "inconclusive"}
    good_i = direction * i["mean"] > 0 and (i["p"] if direction > 0 else i["p_neg"]) < 0.05
    tl_ok = np.isfinite(i.get("tloc_loc", np.nan)) and direction * i["tloc_loc"] > 0
    h_same = np.isfinite(h.get("mean", np.nan)) and direction * h["mean"] > 0
    bad_i = direction * i["mean"] < 0 and (i["p_neg"] if direction > 0 else i["p"]) < 0.05
    sup = good_i and h_same and tl_ok
    con = bad_i and not h_same
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "tloc_same_sign": bool(tl_ok)}


def monet_verdict(st: dict, st_model: dict) -> dict:
    v = ST.verdict(st)
    ok = np.isfinite(st_model["IS"].get("mean", np.nan)) and st_model["IS"]["mean"] > 0
    if (v["verdict"] == "supports" or v["tier_3a"]) and not ok:
        v = {**v, "verdict": "inconclusive" if v["verdict"] == "supports" else v["verdict"], "tier_3a": False, "all_model_fail": True}
    return v


def pool(per_coin: dict[str, dict]) -> dict:
    """{coin: {date: x}} -> {date: mean over coins with a finite value}."""
    acc: dict = {}
    for d in per_coin.values():
        for k, x in d.items():
            if x is not None and np.isfinite(x):
                acc.setdefault(k, []).append(x)
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ====================================================================== loading
def load():
    days = {c: pl.read_parquet(EV.OUT / f"days_{c}.parquet") for c in COINS}
    trades = {c: pl.read_parquet(EV.OUT / f"trades_{c}.parquet") for c in COINS}
    payer = pl.read_parquet(EV.OUT / "payer.parquet")
    perp = pl.read_parquet(EV.OUT / "perp.parquet")
    return days, trades, payer, perp


def events_of(days: pl.DataFrame) -> list[date]:
    return sorted(days.filter(pl.col("is_event") & pl.col("ok").fill_null(False))["day"].to_list())


# ====================================================================== pricing
def pricing(days: dict, every: list[date], weeks=EV.MATCH_WEEKS) -> dict:
    """Per coin {date: metrics} for the event premium and its pieces."""
    out = {}
    for c in COINS:
        d = days[c].filter(pl.col("ok").fill_null(False))
        rec = {r["day"]: r for r in d.iter_rows(named=True)}
        res = {}
        for D in events_of(days[c]):
            m = [x for x in EV.matched_days(D, every, weeks) if x in rec and np.isfinite(rec[x]["rv1"])]
            e = rec[D]
            if not m or not np.isfinite(e["rv1"]):
                continue
            wm = np.array([rec[x]["w1"] for x in m])
            rm = np.array([rec[x]["rv1"] for x in m])
            wb = float(wm.mean())
            pi = ((e["w1"] - e["rv1"]) - float(np.mean(wm - rm))) / wb
            lg = math.log(e["w1"] / max(e["rv1"], 0.01 * e["w1"])) - float(np.mean([math.log(w / max(r, 0.01 * w)) for w, r in zip(wm, rm, strict=True)]))
            r = {"pi": pi, "iev": e["w1"] / wb - 1, "rev": (e["rv1"] - rm.mean()) / wb, "log": lg, "n_m": len(m), "w_e": e["w1"], "w_bar": wb,
                 "rv_e": e["rv1"], "rv_bar": float(rm.mean()), "vrp_e": 1 - e["rv1"] / e["w1"], "vrp_m": float(np.mean(1 - rm / wm)),
                 "sig_e": e["sig1"], "sig_bar": float(np.mean([rec[x]["sig1"] for x in m]))}
            if e.get("e2") is not None and np.isfinite(e.get("w2") or np.nan) and e["tau2"] > e["tau1"]:
                fv = (e["w2"] - e["w1"]) / (e["tau2"] - e["tau1"]) * e["tau1"]
                r["iev_ts"] = (e["w1"] - fv) / wb
                if (e["e2"] - D).days == 2 and np.isfinite(e["rv2"]):
                    r["rev_ts"] = (e["rv1"] - e["rv2"]) / wb
                    r["pi_ts"] = r["iev_ts"] - r["rev_ts"]
            res[D] = r
        out[c] = res
    return out


def field(pr: dict, key: str, coins=COINS, dates: set | None = None) -> dict:
    return pool({c: {d: r.get(key, np.nan) for d, r in pr[c].items() if dates is None or d in dates} for c in coins})


# ====================================================================== trades
def trade_map(trades: dict, strat: str, hedge: str, col: str) -> dict[str, dict]:
    """{coin: {day: value % of CAP}} for one strategy / hedge / column."""
    out = {}
    for c in COINS:
        t = trades[c].filter((pl.col("strat") == strat) & (pl.col("hedge") == hedge))
        out[c] = {d: float(x) / CM.CAP * 100 for d, x in zip(t["day"].to_list(), t[col].to_list(), strict=True) if x is not None}
    return out


def event_only(m: dict[str, dict], evs: dict[str, list[date]]) -> dict[str, dict]:
    return {c: {d: v for d, v in m[c].items() if d in set(evs[c])} for c in COINS}


def paired(m: dict[str, dict], evs: dict[str, list[date]], every: list[date], weeks=EV.MATCH_WEEKS) -> dict[str, dict]:
    out = {}
    for c in COINS:
        r = {}
        for D in evs[c]:
            if D not in m[c]:
                continue
            mm = [m[c][x] for x in EV.matched_days(D, every, weeks) if x in m[c]]
            if mm:
                r[D] = m[c][D] - float(np.mean(mm))
        out[c] = r
    return out


# ====================================================================== payer
def payer_stats(payer: pl.DataFrame, every: list[date], window: str = "pre") -> dict:
    keys = ("I", "I_put", "I_call", "I_big", "I_small", "I_near", "I_far", "prem_usd", "put_share")
    out = {k: {} for k in keys}
    p = payer.filter(pl.col("window") == window)
    for c in COINS:
        pc = p.filter(pl.col("coin") == c)
        by = {(r["event"], r["day"]): r for r in pc.iter_rows(named=True)}
        for k in keys:
            res = {}
            for D in sorted({r["event"] for r in pc.iter_rows(named=True)}):
                e = by.get((D, D))
                if e is None or e.get(k) is None:
                    continue
                mm = [by[(D, x)][k] for x in EV.matched_days(D, every) if (D, x) in by and by[(D, x)].get(k) is not None]
                if mm:
                    res[D] = e[k] - float(np.mean(mm))
            out[k][c] = res
    return out


# ====================================================================== perp
def perp_stats(perp: pl.DataFrame) -> dict:
    out = {"p1": {}, "p2": {}, "zpost": {}, "absz_e": {}, "absz_m": {}, "rvratio_lin": {}}
    for c in COINS:
        pc = perp.filter(pl.col("coin") == c)
        p1, p2, zp, ae, am, rl = {}, {}, {}, {}, {}, {}
        for D in sorted(set(pc["event"].to_list())):
            g = pc.filter(pl.col("event") == D)
            e = g.filter(pl.col("is_event"))
            m = g.filter(~pl.col("is_event"))
            if e.height == 0:
                continue
            er = e.row(0, named=True)
            rvm = m["rv"].drop_nans().to_numpy()
            if len(rvm) and np.isfinite(er["rv"]) and er["rv"] > 0:
                p1[D] = math.log(er["rv"] / rvm.mean())
                rl[D] = er["rv"] / rvm.mean()
            p2[D] = er["z_pre"]
            zp[D] = er["z_post"]
            ae[D] = er["absz_w"]
            am[D] = float(np.nanmean(m["absz_w"].to_numpy())) if m.height else float("nan")
        out["p1"][c], out["p2"][c], out["zpost"][c], out["absz_e"][c], out["absz_m"][c], out["rvratio_lin"][c] = p1, p2, zp, ae, am, rl
    return out


# ====================================================================== book test
def stream(trades: dict, strat: str, hedge: str, mode: str, evs: dict[str, list[date]]) -> dict:
    """{book day: pooled net / CAP} on event days (coins live that day averaged)."""
    m = event_only(trade_map(trades, strat, hedge, f"net_{mode}"), evs)
    return {d: v / 100.0 for d, v in pool(m).items()}


def per_year(series: dict) -> dict:
    acc: dict = {}
    for d, v in series.items():
        if np.isfinite(v):
            acc.setdefault(d.year, []).append(v)
    return {str(y): {"n": len(v), "mean": float(np.mean(v))} for y, v in sorted(acc.items())}


def subperiods(series: dict) -> dict:
    cuts = (("2020-21", date(2020, 1, 1), date(2022, 1, 1)), ("2022-23", date(2022, 1, 1), date(2024, 1, 1)),
            ("2024-26H1", date(2024, 1, 1), EV.CUT), ("HO", EV.CUT, date(2027, 1, 1)))
    out = {}
    for name, a, b in cuts:
        v = np.array([x for d, x in series.items() if a <= d < b and np.isfinite(x)])
        out[name] = {"n": len(v), "mean": float(v.mean()) if len(v) else float("nan"), "share_pos": float(np.mean(v > 0)) if len(v) else float("nan")}
    ks = sorted(d for d in series if d < EV.CUT and np.isfinite(series[d]))
    v = np.array([series[k] for k in ks])
    out["ar1_IS"] = float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 else float("nan")
    return out


def run() -> dict:
    days, trades, payer, perp = load()
    sched, every = EV.schedule()
    stmt_hour = {d: int((s - EV.ms_of(d)) // EV.H_MS) for d, s in sched}
    evs = {c: events_of(days[c]) for c in COINS}
    res: dict = {"events": {c: [str(d) for d in evs[c]] for c in COINS}, "fomcbase_check": EV.check_fomcbase(sched)}

    # ---------------- pricing
    pr = pricing(days, every)
    prp = pricing(days, every, EV.PIT_WEEKS)
    S: dict = {}
    S["H-O6F-1"] = seg_stats(field(pr, "pi"))
    S["H-O6F-1a"] = seg_stats(field(pr, "iev"))
    S["H-O6F-1c"] = seg_stats(field(pr, "log"))
    res["pricing_detail"] = {
        "rev": seg_stats(field(pr, "rev")), "vrp_e": seg_stats(field(pr, "vrp_e")), "vrp_m": seg_stats(field(pr, "vrp_m")),
        "w_ratio_median_IS": float(np.median([1 + v for d, v in field(pr, "iev").items() if d < EV.CUT])),
        "sig_e_mean_IS": float(np.mean([v for d, v in field(pr, "sig_e").items() if d < EV.CUT])),
        "sig_bar_mean_IS": float(np.mean([v for d, v in field(pr, "sig_bar").items() if d < EV.CUT])),
        "n_matched_mean": float(np.mean([r["n_m"] for c in COINS for r in pr[c].values()])),
        "per_coin": {c: {k: seg_stats(field(pr, k, (c,))) for k in ("pi", "iev", "rev", "log")} for c in COINS},
        "per_event": {c: {str(d): {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for d, r in pr[c].items()} for c in COINS},
    }
    res["D-O6F-1d"] = {"pi": subperiods(field(pr, "pi")), "iev": subperiods(field(pr, "iev")), "rev": subperiods(field(pr, "rev")),
                       "pi_per_year": per_year(field(pr, "pi"))}
    res["D-O6F-1e"] = {"iev_ts": seg_stats(field(pr, "iev_ts")), "rev_ts": seg_stats(field(pr, "rev_ts")), "pi_ts": seg_stats(field(pr, "pi_ts"))}

    # ---------------- payer
    ps = payer_stats(payer, every, "pre")
    S["H-O6F-2"] = seg_stats(pool(ps["I"]))
    post = payer_stats(payer, every, "post")
    res["D-O6F-2b"] = {**{k: seg_stats(pool(ps[k])) for k in ps if k != "I"},
                       "post_I": seg_stats(pool(post["I"])), "post_I_put": seg_stats(pool(post["I_put"])),
                       "per_coin_I": {c: seg_stats(ps["I"][c]) for c in COINS}}
    lv = payer.filter((pl.col("window") == "pre"))
    res["D-O6F-2b"]["level_I_event_mean"] = float(lv.filter(pl.col("is_event"))["I"].mean())
    res["D-O6F-2b"]["level_I_matched_mean"] = float(lv.filter(~pl.col("is_event"))["I"].mean())

    # ---------------- payment in the instrument (gross at mid, BAND10 at zero cost)
    g = trade_map(trades, "M1", "BAND10", "gross_mid")
    S["H-O6F-3a"] = seg_stats(pool(paired(g, evs, every)))
    res["payment_level_gross_event"] = seg_stats(pool(event_only(g, evs)))
    res["payment_level_gross_matched"] = seg_stats(pool({c: {d: v for d, v in g[c].items() if d not in set(evs[c])} for c in COINS}))

    # ---------------- monetisations
    mon = {}
    for sid, strat, hedge in (("H-O6F-M1", "M1", "BAND10"), ("H-O6F-M1b", "M1b", "BAND10"), ("H-O6F-M3", "M3", "BAND10")):
        st = {m: seg_stats(pool(event_only(trade_map(trades, strat, hedge, f"net_{m}"), evs))) for m in MODES}
        S[sid] = st["hier"]
        mon[sid] = {"modes": st, "verdict": monet_verdict(st["hier"], st["model"])}
        tm = event_only(trade_map(trades, strat, hedge, "net_hier"), evs)
        pooled = pool(tm)
        mon[sid]["sub_IS_model"] = seg_stats({d: v for d, v in pooled.items() if d < TICK0})["IS"]
        mon[sid]["sub_IS_ticks"] = seg_stats({d: v for d, v in pooled.items() if d >= TICK0})["IS"]
        mon[sid]["per_coin"] = {c: seg_stats(tm[c]) for c in COINS}
        mon[sid]["per_year"] = per_year(pooled)
        mon[sid]["unhedged"] = seg_stats(pool(event_only(trade_map(trades, strat, "none", "net_hier"), evs)))
        mon[sid]["gross_mid"] = seg_stats(pool(event_only(trade_map(trades, strat, hedge, "gross_mid"), evs)))
        mon[sid]["cost_hier"] = seg_stats(pool(event_only(trade_map(trades, strat, hedge, "cost_hier"), evs)))
    nm1 = trade_map(trades, "M1", "BAND10", "net_hier")
    S["H-O6F-M1x"] = seg_stats(pool(paired(nm1, evs, every)))
    res["monetisation"] = mon

    # ---------------- perp
    pp = perp_stats(perp)
    S["H-O6F-P1"] = seg_stats(pool(pp["p1"]))
    S["H-O6F-P2"] = seg_stats(pool(pp["p2"]))
    res["D-O6F-P3"] = {"z_post": seg_stats(pool(pp["zpost"])), "absz_event": seg_stats(pool(pp["absz_e"])),
                       "absz_matched": seg_stats(pool(pp["absz_m"])), "rv_ratio_linear": seg_stats(pool(pp["rvratio_lin"])),
                       "per_coin_p1": {c: seg_stats(pp["p1"][c]) for c in COINS}, "per_coin_p2": {c: seg_stats(pp["p2"][c]) for c in COINS},
                       "fair_vs_priced_bump_IS": {"priced_iev_over_wbar": S["H-O6F-1a"]["IS"]["mean"],
                                                  "realised_rev_over_wbar_option_dates": res["pricing_detail"]["rev"]["IS"]["mean"],
                                                  "perp_rv_ratio_all_dates": seg_stats(pool(pp["rvratio_lin"]))["IS"]["mean"]}}

    # ---------------- book test
    nm1_all = nm1
    bk = {}
    for name, strat, hedge in (("M1", "M1", "BAND10"), ("M1_none", "M1", "none"), ("M1b", "M1b", "BAND10"), ("M3", "M3", "BAND10"),
                               ("STR25", "STR25", "BAND10")):
        s = stream(trades, strat, hedge, "hier", evs)
        bk[name] = CM.book_test(s, date(2021, 1, 1))
        bk[name]["vol13"] = CM.book_test(s, date(2021, 1, 1), volscale=True)
    res["D-O6F-BKn"] = bk
    # post hoc (labelled, no verdict): why the unhedged M1 stream opens the 3a gate - window and FOMC specificity
    u = trade_map(trades, "M1", "none", "net_hier")
    ue = pool(event_only(u, evs))
    res["posthoc_unhedged_M1"] = {"per_year": per_year(ue), "IS_2021on": seg_stats({d: v for d, v in ue.items() if d.year >= 2021})["IS"],
                                  "paired_event_minus_matched": seg_stats(pool(paired(u, evs, every))),
                                  "matched_days_level": seg_stats(pool({c: {d: v for d, v in u[c].items() if d not in set(evs[c])} for c in COINS})),
                                  "hedged_matched_days_level": seg_stats(pool({c: {d: v for d, v in nm1_all[c].items() if d not in set(evs[c])}
                                                                               for c in COINS}))}
    t3a = [k for k in ("H-O6F-M1", "H-O6F-M1b", "H-O6F-M3") if mon[k]["verdict"].get("tier_3a")]
    bk_name = {"H-O6F-M1": "M1", "H-O6F-M1b": "M1b", "H-O6F-M3": "M3"}[t3a[0]] if (t3a and "H-O6F-M1" not in t3a) else "M1"
    b = bk[bk_name]
    wi, wh = b.get("IS", {}).get("wf", {}), b.get("HO", {}).get("wf", {})
    di, dh = wi.get("delta", float("nan")), wh.get("delta", float("nan"))
    di = 0.0 if not np.isfinite(di) else di
    dh = 0.0 if not np.isfinite(dh) else dh
    p_le = wi.get("p_le0", 1.0) if np.isfinite(wi.get("p_le0", np.nan)) else 1.0
    p_ge = wi.get("p_ge0", 1.0) if np.isfinite(wi.get("p_ge0", np.nan)) else 1.0
    bk_v = "supports" if (di > 0 and p_le < 0.15 and dh > 0) else ("contradicts" if (di < 0 and p_ge < 0.05 and dh <= 0) else "inconclusive")
    res["H-O6F-BK"] = {"stream": bk_name, "verdict": bk_v, "wf_IS": wi, "wf_HO": wh, "gates": b.get("gates")}

    # ---------------- neighbourhood
    nb = {}
    fb = set(EV.fomcbase_dates())
    nb["a_STR25"] = seg_stats(pool(event_only(trade_map(trades, "STR25", "BAND10", "net_hier"), evs)))
    nb["b_M1_unhedged"] = mon["H-O6F-M1"]["unhedged"]
    m2 = trade_map(trades, "M1_2D", "BAND10", "net_hier")
    nb["c_M1_2D_net"] = seg_stats(pool(event_only(m2, evs)))
    nb["c_M1_2D_paired"] = seg_stats(pool(paired(m2, evs, every)))
    nb["d_pi_pit"] = seg_stats(field(prp, "pi"))
    nb["d_M1x_pit"] = seg_stats(pool(paired(nm1, evs, every, EV.PIT_WEEKS)))
    nb["e_fomcbase_pi"] = seg_stats(field(pr, "pi", dates=fb))
    nb["e_fomcbase_M1"] = seg_stats({d: v for d, v in pool(event_only(nm1, evs)).items() if d in fb})
    nb["e_fomcbase_per_event_pi"] = {str(d): v for d, v in field(pr, "pi", dates=fb).items()}
    nb["f_pi_BTC"] = seg_stats(field(pr, "pi", ("BTC",)))
    nb["f_pi_ETH"] = seg_stats(field(pr, "pi", ("ETH",)))
    nb["f_M1_BTC"] = mon["H-O6F-M1"]["per_coin"]["BTC"]
    nb["f_M1_ETH"] = mon["H-O6F-M1"]["per_coin"]["ETH"]
    pi_all = field(pr, "pi")
    nb["g_pi_EDT18"] = seg_stats({d: v for d, v in pi_all.items() if stmt_hour.get(d) == 18})
    nb["g_pi_EST19"] = seg_stats({d: v for d, v in pi_all.items() if stmt_hour.get(d) == 19})
    nb_p = {k: v["IS"]["p"] for k, v in nb.items() if isinstance(v, dict) and "IS" in v and np.isfinite(v["IS"].get("p", np.nan))}
    res["D-O6F-N"] = {**nb, "bh_q_IS": ST.bh(nb_p)}

    # ---------------- execution coverage
    cov = {}
    for c in COINS:
        t = trades[c].filter(pl.col("is_event"))
        for strat in ("M1", "M1b", "M3", "STR25"):
            for s in ("IS", "HO"):
                x = t.filter((pl.col("strat") == strat) & (pl.col("hedge") == "BAND10")
                             & (pl.col("day").map_elements(lambda d: EV.seg(d), return_dtype=pl.String) == s))
                xt = x.filter(pl.col("day") >= TICK0)
                if x.height == 0:
                    continue
                cov[f"{c}_{strat}_{s}"] = {
                    "n": x.height, "n_tick_window": xt.height,
                    "print_share_tick_window": float(xt["n_print"].sum() / xt["n_legs"].sum()) if xt.height else None,
                    "cross_bp_med": float(xt["cross_bp_med"].drop_nulls().median()) if strat != "M3" and xt.height and xt["cross_bp_med"].drop_nulls().len() else None,
                    "cost_hier_pctS_mean": float((x["cost_hier"] / CM.CAP * 100).mean()),
                    "cost_model_pctS_mean": float((x["cost_model"] / CM.CAP * 100).mean()),
                    "cost_hier_pctS_tick_window": float((xt["cost_hier"] / CM.CAP * 100).mean()) if xt.height else None,
                    "cost_model_pctS_tick_window": float((xt["cost_model"] / CM.CAP * 100).mean()) if xt.height else None,
                    "hedge_cost_pctS": float((x["hedge_cost"] / CM.CAP * 100).mean()),
                    "funding_pctS": float((x["funding"] / CM.CAP * 100).mean())}
    res["D-O6F-0"] = cov

    # ---------------- break-even check (registered formula) on the event days
    be = {}
    for c in COINS:
        t = trades[c].filter(pl.col("is_event") & (pl.col("strat") == "M1") & (pl.col("hedge") == "BAND10"))
        prem = (t["debit_mid"].abs() / CM.CAP * 100).to_numpy()
        cst = ((t["cost_hier"] + t["dfee"] + t["hedge_cost"]) / CM.CAP * 100).to_numpy()
        be[c] = {"premium_pctS_mean": float(prem.mean()), "cost_pctS_mean": float(cst.mean()), "breakeven_vrp": float(np.mean(2 * cst / prem)),
                 "event_vrp_mean_IS": float(np.mean([r["vrp_e"] for d, r in pr[c].items() if d < EV.CUT])),
                 "matched_vrp_mean_IS": float(np.mean([r["vrp_m"] for d, r in pr[c].items() if d < EV.CUT]))}
    res["breakeven"] = be

    # ---------------- verdicts, BH, DSR
    V: dict = {}
    for k in ("H-O6F-1", "H-O6F-1a", "H-O6F-1c", "H-O6F-2", "H-O6F-3a", "H-O6F-M1x", "H-O6F-P1", "H-O6F-P2"):
        V[k] = pricing_verdict(S[k])
    for k in ("H-O6F-M1", "H-O6F-M1b", "H-O6F-M3"):
        V[k] = mon[k]["verdict"]
    V["H-O6F-BK"] = {"verdict": bk_v}
    fam = {k: S[k]["IS"]["p"] for k in ("H-O6F-1a", "H-O6F-1c", "H-O6F-2", "H-O6F-3a", "H-O6F-M1", "H-O6F-M1x", "H-O6F-M1b", "H-O6F-M3",
                                        "H-O6F-P1", "H-O6F-P2")}
    fam["H-O6F-BK"] = p_le
    res["bh_q"] = ST.bh(fam)
    # DSR: per-event series of every monetisation configuration evaluated (strategies x hedge x execution modes) + pricing /
    # payer / perp / neighbourhood series
    cfg = [("M1", "BAND10"), ("M1", "none"), ("M1b", "BAND10"), ("M1b", "none"), ("M3", "BAND10"), ("M3", "none"), ("STR25", "BAND10"),
           ("M1_2D", "BAND10")]
    srs = []
    for strat, hedge in cfg:
        for m in MODES:
            v = [x for d, x in pool(event_only(trade_map(trades, strat, hedge, f"net_{m}"), evs)).items() if d < EV.CUT]
            if len(v) > 5 and np.std(v) > 0:
                srs.append(np.mean(v) / np.std(v, ddof=1))
    n_other = 4 + 1 + 9 + 3 + len(nb_p)       # pricing forms, M1x, payer splits, perp, neighbourhood cells
    n_o6f = len(cfg) * len(MODES) + n_other
    res["n_trials_dsr"] = {"prior": N_PRIOR, "o6fomc": n_o6f, "total": N_PRIOR + n_o6f}
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 2 else 0.01
    x_m1 = np.array([x for d, x in pool(event_only(nm1, evs)).items() if d < EV.CUT])
    res["dsr_M1"] = ST.deflated_sharpe(x_m1, N_PRIOR + n_o6f, var_sr, 8.0)
    best = max(cfg, key=lambda sh: np.mean([x for d, x in pool(event_only(trade_map(trades, sh[0], sh[1], "net_hier"), evs)).items() if d < EV.CUT]))
    xb = np.array([x for d, x in pool(event_only(trade_map(trades, best[0], best[1], "net_hier"), evs)).items() if d < EV.CUT])
    res["dsr_best"] = {"cfg": list(best), **ST.deflated_sharpe(xb, N_PRIOR + n_o6f, var_sr, 8.0)}
    res["stats"] = S
    res["verdicts"] = V
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, date):
        return str(o)
    return o


if __name__ == "__main__":
    r = _clean(run())
    p = EV.OUT / "results.json"
    CM._guard(p)
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    for k, v in r["verdicts"].items():
        s = r["stats"].get(k, {})
        i, h = s.get("IS", {}), s.get("HO", {})
        print(k, v["verdict"], "IS", i.get("n"), i.get("mean"), i.get("t"), "HO", h.get("n"), h.get("mean"))
