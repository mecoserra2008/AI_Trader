"""USHOL premise D-USHOL-P (committed alone before registration; never reads a holiday's own RV24, |r| or QLIKE).

  rb    RB-1: H-W1 (R-VOL-1's weekend multiplier, the parent CRYTRAIT reproduced) from frozen studies.weekend_study +
        verdicts.h_w1 at H-W1's run time: clean_holdout median rv_ratio 0.8178811 over 18 weekends must be exact; BTC RV24 from
        deskxr.bn_bars_frame + signat.next24 equals SIGHAR's bn_panel rv24 on the overlapping NON-holiday origins.
  cal   QQQ-gap holidays vs the rule-based NYSE list 2015-01-01 .. QQQ's last row; counts per era / period; matched-day counts
        under the literal and the frozen rule (presence of a value only); the registered matched rule is fixed here.
  ps    PS-1(d) design-null simulations on real log values of ordinary days (BTC RV24 2021-26, BTC-USD |r| 2015-20):
        false pass / contradiction of the ideation's literal reading (no null clause) and of the registered reading (with the
        null q05 clause); recovery of an injected lr; IP-1 power IS and HO. OSA-USHOL-SIGMA: real-noise calibration of the
        QLIKE multipliers on ordinary-day pseudo sets and power.
Run: governor ... -- .venv/Scripts/python.exe -m ai_trader.research.ushol.premise
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.ushol import common as C
from ai_trader.research.ushol import data as D
from ai_trader.research.ushol import stats as S

N_SIM = 400
N_BOOT_SIM = 1000


def part_rb(hol_all: set, rv_btc: dict) -> dict:
    from ai_trader.research import verdicts
    from ai_trader.research.crytrait.premise import W1_AS_OF, W1_REC
    from ai_trader.research.studies import weekend_study
    from ai_trader.research.trend_zoo_study import UNIVERSE

    wk = weekend_study(list(UNIVERSE), W1_AS_OF)
    v = verdicts.h_w1(wk)
    got = {s: v[s][1] for s in v}
    ho = got.get("clean_holdout", {})
    exact = bool(abs(float(ho.get("median_rv_ratio", np.nan)) - W1_REC["clean_holdout"][0]) <= 1e-9 and ho.get("n_weekends") == W1_REC["clean_holdout"][1])
    p = D.sigma_panel(with_rv=True)
    b = p.filter(p["symbol"] == "BTCUSDT")
    diffs, n = [], 0
    for d, rv in zip(b["date"].to_list(), b["rv24"].to_list(), strict=True):
        if d in hol_all or d not in rv_btc:
            continue
        n += 1
        diffs.append(abs(rv_btc[d] / rv - 1.0))
    mx = float(max(diffs)) if diffs else float("nan")
    return {"h_w1": got, "recorded": W1_REC, "h_w1_ho_exact": exact, "rv_equal_n": n, "rv_equal_max_rel": mx,
            "rv_equal": bool(n > 1000 and mx < 1e-9)}


def _sim_cry(pool: dict, keys_by_seg: dict, cl_by_seg: dict, delta: float, nulls: dict, null_pooled: np.ndarray, seed, n_sim: int) -> dict:
    rng = C.rng(seed)
    reg_pass = lit_pass = contra = lit_contra = 0
    rec = []
    for i in range(n_sim):
        segs = {}
        for s, keys in keys_by_seg.items():
            x = np.array([pool[k][rng.integers(0, len(pool[k]))] for k in keys]) + delta
            segs[s] = (x, cl_by_seg[s])
        r = S.cry_rule(segs, null_pooled, (seed, i), reps=N_BOOT_SIM)
        lit = r["all_evaluable"] and r["lr"] < 0 and r["ub90"] < 0 and not any(v["evaluable"] and v["lb90"] > 0 for v in r["segments"].values())
        reg_pass += r["pass"]
        lit_pass += bool(lit)
        contra += r["contra"]
        lit_contra += bool(r["n"] >= C.MIN_CELL and r["lb90"] > 0)
        rec.append(r["lr"])
    return {"delta": delta, "n_sim": n_sim, "registered_pass": reg_pass / n_sim, "literal_pass": lit_pass / n_sim,
            "contra": contra / n_sim, "literal_contra": lit_contra / n_sim, "mean_lr": float(np.mean(rec))}


def design(val: dict, hol: set, cal: dict, rule: str, seg_of, segs: tuple, start: date, end: date) -> dict:
    """Usable holidays per segment (presence only) and the ordinary-day pool."""
    keys, cls, dates = {}, {}, {}
    for s in segs:
        ds = sorted(d for d in hol if seg_of(d) == s)
        ev = S.diffs(ds, val, hol, cal, rule, read_event=False)
        dates[s] = [e["date"] for e in ev]
        keys[s] = [(s, e["date"].weekday()) for e in ev]
        cls[s] = S.clusters(dates[s]) if dates[s] else np.zeros(0, int)
    pool = S.null_pool(seg_of, val, hol, cal, rule, start, end)
    return {"keys": keys, "cls": cls, "dates": dates, "pool": pool}


def ps_cry(dz: dict, segs_is: tuple, seed, deltas=(0.0, -0.10, -0.15), ho: str | None = "HO") -> dict:
    pool = dz["pool"]
    keys_is = {s: dz["keys"][s] for s in segs_is}
    all_keys = [k for s in segs_is for k in dz["keys"][s]]
    null_pooled = S.null_draws(all_keys, pool, C.N_NULL, (seed, 7))
    out = {"pool_sizes": {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(pool.items())},
           "null_pooled_q05": float(np.quantile(null_pooled, 0.05)), "null_pooled_sd": float(null_pooled.std()),
           "is": [_sim_cry(pool, keys_is, dz["cls"], dl, {}, null_pooled, (seed, 11, j), N_SIM) for j, dl in enumerate(deltas)]}
    if ho and dz["keys"].get(ho):
        null_ho = S.null_draws(dz["keys"][ho], pool, C.N_NULL, (seed, 8))
        out["ho"] = [_sim_cry(pool, {ho: dz["keys"][ho]}, dz["cls"], dl, {}, null_ho, (seed, 12, j), N_SIM)
                     for j, dl in enumerate((0.0, -0.15, -0.30))]
    return out


def sigma_days(p, hol: set, cal: dict) -> dict:
    """Per ordinary day: u = RV24 / A of eligible coins (>= MIN_PRIOR_ORIGINS prior origins). Holidays are not read."""
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    q = p.filter(p["k"] > C.MIN_PRIOR_ORIGINS)
    out = {}
    u = (q["rv24"].to_numpy() / (C.FACTOR * 24.0 * q["sigma_1h"].to_numpy() ** 2))
    ds = q["date"].to_list()
    order = np.argsort(np.array([d.toordinal() for d in ds]), kind="stable")
    cur, buf = None, []
    for i in order:
        d = ds[i]
        if d != cur:
            if cur is not None and buf:
                out[cur] = np.array(buf)
            cur, buf = d, []
        if d.weekday() < 5 and d not in hol and d not in rel and np.isfinite(u[i]) and u[i] > 0:
            buf.append(u[i])
    if cur is not None and buf:
        out[cur] = np.array(buf)
    return out


def ps_sigma(udays: dict, keys: list, seed, ks=(1.0, float(np.exp(-0.15)), 0.80, 0.64)) -> dict:
    pool: dict = {}
    for d, u in udays.items():
        s = C.era_of(d)
        if s is not None:
            pool.setdefault((s, d.weekday()), []).append(u)
    rng = C.rng(seed)
    res = {}
    for k in ks:
        tz, td, cells = [], [], []
        mu_z = mu_d = 0.0
        for key in keys:                                   # the sampling expectation of zbar / dbar at scale k
            zz = [S.day_ql(u * k) for u in pool[key]]
            mu_z += np.mean([h - (1 - C.MARGIN) * a for a, h in zz]) / len(keys)
            mu_d += np.mean([h - a for a, h in zz]) / len(keys)
        for _ in range(N_SIM * 2):
            qa, qh = [], []
            for key in keys:
                u = pool[key][rng.integers(0, len(pool[key]))] * k
                a, h = S.day_ql(u)
                qa.append(a)
                qh.append(h)
            c = S.sigma_cell(np.array(qa), np.array(qh))
            tz.append((c["zbar"] - mu_z) / c["se_z"])
            td.append((c["dbar"] - mu_d) / c["se_d"])
            cells.append(c)
        res[k] = {"tz": np.array(tz), "td": np.array(td), "cells": cells, "mu_z": float(mu_z), "mu_d": float(mu_d)}
    m_pass = max(1.96, float(np.ceil(-np.quantile(res[1.0]["tz"], 0.025) * 100) / 100))
    m_contra = max(1.96, float(np.ceil(np.quantile(res[1.0]["td"], 0.975) * 100) / 100))
    out = {"m_pass": m_pass, "m_contra": m_contra, "n_days": len(keys), "by_scale": {}}
    for k, r in res.items():
        rr = [S.sigma_rule(c, m_pass, m_contra) for c in r["cells"]]
        nom = [S.sigma_rule(c, C.Z95, C.Z95) for c in r["cells"]]
        out["by_scale"][f"{k:.4f}"] = {"mu_z": r["mu_z"], "mu_d": r["mu_d"], "pass": float(np.mean([x["pass"] for x in rr])),
                                       "contra": float(np.mean([x["contra"] for x in rr])),
                                       "nominal_pass": float(np.mean([x["pass"] for x in nom])),
                                       "nominal_contra": float(np.mean([x["contra"] for x in nom])),
                                       "tz_q025": float(np.quantile(r["tz"], 0.025)), "td_q975": float(np.quantile(r["td"], 0.975))}
    return out


def main() -> dict:
    t0 = datetime.now(UTC)
    cal = D.calendar()
    q = D.qqq_dates()
    gap = set(D.gap_holidays(date(2015, 1, 1)))
    hand = D.hand_holidays(2015, 2026)
    hand_in = {d: n for d, n in hand.items() if d <= q[-1]}
    only_gap = sorted(gap - set(hand_in))
    only_hand = sorted(set(hand_in) - gap)
    hol = gap                                               # the registered definition (weekday without a QQQ row)
    C.log("calendar", len(gap), only_gap, only_hand)

    rv_btc, info_btc = D.rv_daily("BTCUSDT")
    rv_eth, info_eth = D.rv_daily("ETHUSDT")
    absr, zeros = D.btcusd_abs()
    C.log("series", len(rv_btc), len(rv_eth), len(absr))

    rb = part_rb(hol, rv_btc)
    C.log("rb", rb["h_w1_ho_exact"], rb["rv_equal"], rb["rv_equal_max_rel"])

    counts = {}
    for rule in ("literal", "frozen"):
        cnt = {}
        for s in C.ERAS:
            ds = sorted(d for d in hol if C.era_of(d) == s)
            ev = S.diffs(ds, rv_btc, hol, cal, rule, read_event=False)
            cnt[s] = {"holidays": len(ds), "usable": len(ev), "matched_median": float(np.median([e["n_matched"] for e in ev])) if ev else None,
                      "matched_min": min((e["n_matched"] for e in ev), default=None),
                      "dropped": [str(d) for d in ds if d not in {e["date"] for e in ev}]}
        for s in C.PERIODS:
            ds = sorted(d for d in hol if C.period_of(d) == s)
            ev = S.diffs(ds, absr, hol, cal, rule, read_event=False)
            cnt[s] = {"holidays": len(ds), "usable": len(ev), "matched_median": float(np.median([e["n_matched"] for e in ev])) if ev else None,
                      "dropped": [str(d) for d in ds if d not in {e["date"] for e in ev}]}
        counts[rule] = cnt
    # registered matched rule (fixed here from counts only): the ideation's literal wording unless it leaves an IS era below
    # 80 % of its holidays or a median below 3 matched days; then FOMCX's frozen rule.
    lit = counts["literal"]
    lit_ok = all(lit[s]["usable"] >= 0.8 * lit[s]["holidays"] and (lit[s]["matched_median"] or 0) >= 3 for s in C.IS_ERAS)
    rule = "literal" if lit_ok else "frozen"
    C.log("rule", rule, {s: (lit[s]["usable"], lit[s]["holidays"], lit[s]["matched_median"]) for s in C.ERAS})

    dz = design(rv_btc, hol, cal, rule, C.era_of, tuple(C.ERAS), date(2021, 1, 1), date(2026, 12, 22))
    ps = ps_cry(dz, C.IS_ERAS, (C.SEED, 1))
    C.log("ps cry", ps["is"], ps.get("ho"))
    dzb = design(absr, hol, cal, rule, C.period_of, tuple(C.PERIODS), date(2015, 1, 1), date(2021, 1, 1))
    psb = ps_cry(dzb, tuple(C.PERIODS), (C.SEED, 2), deltas=(0.0, -0.30, -0.15), ho=None)
    C.log("ps btcd", psb["is"])

    p = D.sigma_panel(with_rv=True)
    ud = sigma_days(p, hol, cal)
    elig = p.filter(p["k"] > C.MIN_PRIOR_ORIGINS)
    pdates = set(elig["date"].to_list())
    hol_sig = {s: sorted(d for d in hol if C.era_of(d) == s and d in pdates) for s in C.ERAS}
    keys_is = [(C.era_of(d), d.weekday()) for s in C.IS_ERAS for d in hol_sig[s]]
    keys_ho = [(C.era_of(d), d.weekday()) for d in hol_sig["HO"]]
    sig_is = ps_sigma(ud, keys_is, (C.SEED, 3))
    sig_ho = ps_sigma(ud, keys_ho, (C.SEED, 4)) if len(keys_ho) >= C.MIN_CELL else None
    C.log("ps sigma", sig_is["m_pass"], sig_is["m_contra"], sig_ho and (sig_ho["m_pass"], sig_ho["m_contra"]))

    fam = {lab: C.ledger_family(lab) for lab in ("TRAIT", "DESKAUD")}
    ntr = {"FORECAST": C.n_trials("FORECAST"), "PROGRAM": C.n_trials("PROGRAM")}
    pins = {"inputs": C.input_pins(), "functions": C.fn_pins()}
    checks = {
        "rb_h_w1_ho_exact": rb["h_w1_ho_exact"],
        "rb_rv24_equal_sighar_panel": rb["rv_equal"],
        "qqq_sha_matches_ideation": pins["inputs"]["QQQ"].startswith(C.PINNED["QQQ"]),
        "events_sha_matches_ideation": pins["inputs"]["events"].startswith(C.PINNED["EVENTS"]),
        "calendar_qqq_equals_hand_list": not only_gap and not only_hand,
        "is_eras_have_min_cell": all(len(dz["keys"][s]) >= C.MIN_CELL for s in C.IS_ERAS),
        "ho_has_min_cell": len(dz["keys"]["HO"]) >= C.MIN_CELL,
        "registered_reading_false_pass_le_5pct": ps["is"][0]["registered_pass"] <= 0.05,
        "registered_reading_false_contra_le_5pct": ps["is"][0]["contra"] <= 0.05,
        "btcd_false_pass_le_5pct": psb["is"][0]["registered_pass"] <= 0.05,
        "injected_lr_recovered": abs(ps["is"][2]["mean_lr"] - ps["is"][0]["mean_lr"] + 0.15) < 0.03,
        "sigma_multipliers_derived": bool(np.isfinite(sig_is["m_pass"]) and sig_is["m_pass"] >= 1.96 and sig_is["m_contra"] >= 1.96),
        "family_labels_map": fam == {"TRAIT": "FORECAST", "DESKAUD": "FORECAST"},
    }
    out = {"version": C.VERSION, "created_utc": t0.isoformat(), "all_pass": all(checks.values()), "checks": checks,
           "rb": rb, "calendar": {"gap_n": len(gap), "only_gap": only_gap, "only_hand": only_hand, "qqq_last": q[-1],
                                  "holidays": {str(d): hand.get(d, "?") for d in sorted(gap)}},
           "counts": counts, "registered_rule": rule,
           "usable": {s: [str(d) for d in dz["dates"][s]] for s in C.ERAS}, "usable_btcd": {s: [str(d) for d in dzb["dates"][s]] for s in C.PERIODS},
           "series": {"btc_days": len(rv_btc), "eth_days": len(rv_eth), "btcusd_days": len(absr), "btcusd_zero_returns": zeros,
                      "btc_info": info_btc, "eth_info": info_eth},
           "ps_cry": ps, "ps_btcd": psb, "sigma": {"holiday_days": {s: [str(d) for d in v] for s, v in hol_sig.items()},
                                                    "is": sig_is, "ho": sig_ho, "ordinary_days": len(ud)},
           "families": fam, "n_trials": ntr, "pins": pins}
    C.save("premise.json", out)
    C.log("all_pass", out["all_pass"], {k: v for k, v in checks.items() if not v})
    return out


if __name__ == "__main__":
    main()
    sys.exit(0)
