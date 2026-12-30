"""USHOL run (after registration): MEC-USHOL-CRY, OSA-USHOL-SIGMA, MEC-USHOL-BTCD as registered; arms carry no verdict weight.

Refuses unless premise.json all_pass and every pin holds (common.gate). Writes data/research/ushol/res.json.
Run: governor ... -- .venv/Scripts/python.exe -m ai_trader.research.ushol.run
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.ushol import common as C
from ai_trader.research.ushol import data as D
from ai_trader.research.ushol import stats as S

RVOL1_VAR = 0.8178811407761732          # H-W1's clean_holdout median weekend rv_ratio (R-VOL-1's input), variance scale


def _segs(val: dict, days_by_seg: dict, hol: set, cal: dict, rule: str) -> tuple[dict, dict]:
    segs, used = {}, {}
    for s, ds in days_by_seg.items():
        ev = S.diffs(sorted(ds), val, hol, cal, rule)
        dts = [e["date"] for e in ev]
        segs[s] = (np.array([e["x"] for e in ev]), S.clusters(dts) if dts else np.zeros(0, int))
        used[s] = [(str(e["date"]), round(e["x"], 4), e["n_matched"]) for e in ev]
    return segs, used


def reading(val: dict, days_by_seg: dict, hol: set, cal: dict, rule: str, seg_of, start: date, end: date, seed, ho: str | None) -> dict:
    """The registered cry_rule on the pooled IS segments (+ the HO cell) with this series' own design-null pool."""
    pool = S.null_pool(seg_of, val, hol, cal, rule, start, end)
    is_days = {s: v for s, v in days_by_seg.items() if s != ho}
    segs, used = _segs(val, is_days, hol, cal, rule)
    keys = {s: [(s, date.fromisoformat(u[0]).weekday()) for u in used[s]] for s in segs}
    allk = [k for s in segs for k in keys[s]]
    null_p = S.null_draws(allk, pool, C.N_NULL, (seed, 1))
    null_s = {s: S.null_draws(keys[s], pool, C.N_NULL, (seed, 2, i)) for i, s in enumerate(segs) if keys[s]}
    r = S.cry_rule(segs, null_p, (seed, 3), null_seg=null_s)
    out = {"is": r, "used": used}
    if ho and days_by_seg.get(ho):
        hs, hu = _segs(val, {ho: days_by_seg[ho]}, hol, cal, rule)
        hk = [(ho, date.fromisoformat(u[0]).weekday()) for u in hu[ho]]
        if hk:
            nh = S.null_draws(hk, pool, C.N_NULL, (seed, 4))
            out["ho"] = S.cry_rule(hs, nh, (seed, 5))
            out["used"][ho] = hu[ho]
    return out


def ho_verdict(is_v: str, ho: dict | None) -> str:
    if ho is None:
        return "inconclusive"
    if ho["contra"]:
        return "contradicts"
    return "supports" if is_v == "supports" and ho["pass"] else "inconclusive"


def sigma_days(p, days: list[date], factor: float, coin: str | None = None) -> tuple[np.ndarray, np.ndarray, list]:
    q = p.filter(p["k"] > C.MIN_PRIOR_ORIGINS)
    if coin:
        q = q.filter(q["symbol"] == coin)
    qa, qh, used = [], [], []
    for d in days:
        r = q.filter(q["date"] == d)
        if r.height == 0:
            continue
        u = r["rv24"].to_numpy() / (C.FACTOR * 24.0 * r["sigma_1h"].to_numpy() ** 2)
        u = u[np.isfinite(u) & (u > 0)]
        if len(u) == 0:
            continue
        a, h = S.day_ql(u, factor)
        qa.append(a)
        qh.append(h)
        used.append((str(d), len(u), round(float(np.mean(u)), 4)))
    return np.array(qa), np.array(qh), used


def main() -> dict:
    pr = C.gate()
    rule = pr["registered_rule"]
    t0 = datetime.now(UTC)
    cal = D.calendar()
    hol = set(D.gap_holidays(date(2015, 1, 1)))
    names = D.hand_holidays(2015, 2026)
    rv_btc, _ = D.rv_daily("BTCUSDT")
    rv_eth, _ = D.rv_daily("ETHUSDT")
    absr, _ = D.btcusd_abs()
    p = D.sigma_panel(with_rv=True)
    by_era = {s: [d for d in hol if C.era_of(d) == s] for s in C.ERAS}
    st, en = date(2021, 1, 1), date(2026, 12, 22)

    res = {"version": C.VERSION, "created_utc": t0.isoformat(), "rule": rule}
    # ---------------------------------------------------------------- MEC-USHOL-CRY
    cry = reading(rv_btc, by_era, hol, cal, rule, C.era_of, st, en, (C.SEED, 100), "HO")
    cry["verdict_is"] = cry["is"]["verdict"]
    cry["verdict_ho"] = ho_verdict(cry["verdict_is"], cry.get("ho"))
    res["MEC-USHOL-CRY"] = cry
    C.log("CRY", cry["is"]["lr"], cry["is"]["ub90"], cry["is"]["null_q05"], cry["verdict_is"], cry.get("ho", {}).get("lr"), cry["verdict_ho"])

    arms = {}
    arms["ETH"] = reading(rv_eth, by_era, hol, cal, rule, C.era_of, st, en, (C.SEED, 110), "HO")
    q = p.filter((pl.col("k") > C.MIN_PRIOR_ORIGINS) & (pl.col("rv24") > 0)).with_columns(pl.col("rv24").log().alias("lrv"))
    g = q.group_by("date").agg(pl.col("lrv").mean().alias("m"), pl.len().alias("n"))
    basket = {d: float(np.exp(m)) for d, m, n in zip(g["date"].to_list(), g["m"].to_list(), g["n"].to_list(), strict=True) if n >= 10}
    arms["basket_geo_mean"] = reading(basket, by_era, hol, cal, rule, C.era_of, date(2021, 5, 1), en, (C.SEED, 120), "HO")
    arms["frozen_rule" if rule == "literal" else "literal_rule"] = reading(rv_btc, by_era, hol, cal, "frozen" if rule == "literal" else "literal",
                                                                            C.era_of, st, en, (C.SEED, 130), "HO")
    after = {}
    for s, ds in by_era.items():
        out = []
        for d in ds:
            n = d + timedelta(days=1)
            while n.weekday() >= 5:
                n += timedelta(days=1)
            if n not in hol:
                out.append(n)
        after[s] = out
    arms["day_after"] = reading(rv_btc, after, hol | set(sum(after.values(), [])), cal, rule, C.era_of, st, en, (C.SEED, 140), "HO")
    pooled_is = lambda f: {"IS": [d for s in C.IS_ERAS for d in by_era[s] if f(d)]}     # noqa: E731
    seg_is = (lambda d: "IS" if date(2021, 1, 1) <= d < C.CUT else None)
    arms["good_friday"] = reading(rv_btc, pooled_is(lambda d: names.get(d) == "good_friday"), hol, cal, rule, seg_is, st, C.CUT, (C.SEED, 150), None)
    arms["monday_only"] = reading(rv_btc, pooled_is(lambda d: d.weekday() == 0), hol, cal, rule, seg_is, st, C.CUT, (C.SEED, 160), None)
    arms["no_year_end"] = reading(rv_btc, pooled_is(lambda d: names.get(d) not in ("thanksgiving", "christmas", "new_year")), hol, cal, rule,
                                  seg_is, st, C.CUT, (C.SEED, 170), None)
    arms["year_end_only"] = reading(rv_btc, pooled_is(lambda d: names.get(d) in ("thanksgiving", "christmas", "new_year")), hol, cal, rule,
                                    seg_is, st, C.CUT, (C.SEED, 180), None)
    res["CRY_arms"] = {k: {"is": {kk: v["is"][kk] for kk in ("n", "lr", "lb90", "ub90", "null_q05", "p_low", "verdict")},
                           "segments": {s: {kk: vv.get(kk) for kk in ("n", "lr", "lb90", "ub90", "p_low")} for s, vv in v["is"]["segments"].items()},
                           "ho": ({kk: v["ho"][kk] for kk in ("n", "lr", "lb90", "ub90", "null_q05")} if v.get("ho") else None)}
                       for k, v in arms.items()}
    C.log("arms", {k: round(v["is"]["lr"], 3) for k, v in res["CRY_arms"].items()})

    # ---------------------------------------------------------------- OSA-USHOL-SIGMA
    sp = pr["sigma"]
    days_is = [date.fromisoformat(x) for s in C.IS_ERAS for x in sp["holiday_days"][s]]
    days_ho = [date.fromisoformat(x) for x in sp["holiday_days"]["HO"]]
    sig = {}
    for seg, days, cal_ in (("IS", days_is, sp["is"]), ("HO", days_ho, sp["ho"])):
        qa, qh, used = sigma_days(p, days, C.HOL_FACTOR)
        cell = S.sigma_cell(qa, qh)
        mp, mc = (cal_["m_pass"], cal_["m_contra"]) if cal_ else (C.Z95, C.Z95)
        sig[seg] = {"cell": cell, "rule": S.sigma_rule(cell, mp, mc), "used": used}
    sig["verdict_is"] = sig["IS"]["rule"]["verdict"]
    sig["verdict_ho"] = ("contradicts" if sig["HO"]["rule"]["contra"] else "supports" if sig["verdict_is"] == "supports" and sig["HO"]["rule"]["pass"]
                         else "inconclusive")
    sarms = {}
    for nm, f in (("factor_0.7", 0.7), ("factor_0.9", 0.9), ("rvol1_weekend_var_0.818", float(np.sqrt(RVOL1_VAR)))):
        qa, qh, _ = sigma_days(p, days_is, f)
        c = S.sigma_cell(qa, qh)
        sarms[nm] = {"cell": c, "rule": S.sigma_rule(c, sp["is"]["m_pass"], sp["is"]["m_contra"])}
    qa, qh, _ = sigma_days(p, days_is, C.HOL_FACTOR, coin="BTCUSDT")
    c = S.sigma_cell(qa, qh)
    sarms["BTC_only"] = {"cell": c, "rule": S.sigma_rule(c, sp["is"]["m_pass"], sp["is"]["m_contra"])}
    sig["arms"] = sarms
    res["OSA-USHOL-SIGMA"] = sig
    C.log("SIGMA", sig["IS"]["cell"], sig["verdict_is"], sig["HO"]["cell"]["ratio"], sig["verdict_ho"])

    # ---------------------------------------------------------------- MEC-USHOL-BTCD
    by_per = {s: [d for d in hol if C.period_of(d) == s] for s in C.PERIODS}
    btcd = reading(absr, by_per, hol, cal, rule, C.period_of, date(2015, 1, 1), date(2021, 1, 1), (C.SEED, 200), None)
    btcd["verdict_is"] = btcd["is"]["verdict"]
    res["MEC-USHOL-BTCD"] = btcd
    C.log("BTCD", btcd["is"]["lr"], btcd["is"]["ub90"], btcd["verdict_is"])

    # ---------------------------------------------------------------- multiplicity
    ps = {"MEC-USHOL-CRY": cry["is"]["p_low"], "OSA-USHOL-SIGMA": sig["IS"]["rule"].get("p_cal"), "MEC-USHOL-BTCD": btcd["is"]["p_low"]}
    hm = C.holm(ps)
    block = {"MEC-USHOL-CRY": cry["verdict_is"]}
    for k, v in (("OSA-USHOL-SIGMA", sig["verdict_is"]), ("MEC-USHOL-BTCD", btcd["verdict_is"])):
        block[k] = "inconclusive" if v == "supports" and not (hm.get(k, 1.0) < 0.10) else v
    ntr = pr["n_trials"]
    res["multiplicity"] = {"decisive_p": ps, "holm": hm, "block_is_verdicts": block,
                           "sidak": {k: {"FORECAST": C.sidak(v, ntr["FORECAST"]), "PROGRAM": C.sidak(v, ntr["PROGRAM"])} for k, v in ps.items()},
                           "n_trials": ntr}
    C.save("res.json", res)
    C.log("done", block)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
