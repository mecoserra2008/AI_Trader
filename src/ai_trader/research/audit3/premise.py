"""AUDIT3 premise step D-AUDIT3-P (charter v3 PS-1; before registration): comparators, mechanics / counts, metric sanity
and power. Counts and mechanics only: no exceedance of a v4 band and no cash / off stop-slip ratio without SPYUSDT is
computed. The printed card is reproduced from the journal, D-XSV4-PIN is recomputed (overlap with IDEATION-12's exact check,
noted), the shadow loop's kline cache is checked against the lake, and COSTSESS's published stop-leg arm (2.33 / 1.53,
SPYUSDT included, already seen) is rebuilt. Power pilots use off-target placebos (pre-journal hours; off-hours-only
pseudo-sessions).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.audit3.premise [comparator counts sanity power]
"""

from __future__ import annotations

import gc
import json
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import stats as ST
from . import tfstop as TF
from . import xsv4 as XV


def _closes_window(lines):
    toks = XV.tokens_of(lines)
    return toks, XV.cache_closes(toks, C.XS_A[0], C.XS_END)


# ============================================================================================== (a) comparators
def comparator() -> dict:
    out: dict = {"checks": {}}
    rows = XV.all_lines()
    pin = XV.pin_check(rows)
    out["pin"] = pin
    n = pin["lines"]
    out["checks"]["weights_pinned_every_line"] = pin["weights_prefix_ok"] == n and pin["files_now_equal_spec"]
    out["checks"]["trained_at_every_line"] = pin["trained_at_ok"] == n
    out["checks"]["S_hour_aligned"] = pin["S_on_hour"] == n and pin["id_matches_S"] == n and pin["newest_close_eq_S"] == n
    out["checks"]["unpinned_lines_identified"] = pin["unpinned_lines"] == 102 and set(pin["code_flag_false_by_file"]) == {"src/ai_trader/ml/hourly.py"}
    # quantile positions: TAUS index 5 = 0.90, 3 = 0.50 (pnn.TAUS, xs_net.TAUS = pnn.TAUS); write_latest prints [3] / [5]
    pnn = C.origin_text("src/ai_trader/ml/pnn.py")
    xl = C.origin_text("src/ai_trader/live/xs_v4.py")
    out["checks"]["taus_index"] = "TAUS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)" in pnn and "TAUS = pnn.TAUS" in C.origin_text("src/ai_trader/ml/xs_net.py")
    out["checks"]["card_prints_q50_q90"] = "{t['vol1h_pct'][3]:.2f} / {t['vol1h_pct'][5]:.2f}" in xl and "{t['har1h_pct'][3]:.2f} / {t['har1h_pct'][5]:.2f}" in xl
    # printed card (every origin version of research/live/xs_v4_LATEST.md) against the journal
    by_id: dict[str, list[dict]] = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    cards = []
    for h, txt in XV.card_versions():
        cards.append({"commit": h, **XV.card_vs_journal(txt, by_id)})
    out["printed"] = cards
    out["checks"]["printed_equals_journal"] = bool(cards) and all(c["rows"] > 0 and c["equal"] == c["rows"] for c in cards)
    # kline cache (scoring source) against lake 1h LAST closes where the lake has the token
    lines = XV.first_lines(rows)
    toks, cc = _closes_window(lines)
    lk = XV.lake_closes(toks, C.XS_A[0], C.XS_END, as_of_ms=C.XS_END + C.H1)
    both = [(s, t) for s in lk for t in lk[s] if t in cc.get(s, {})]
    eq = sum(abs(cc[s][t] - lk[s][t]) <= 1e-9 * abs(lk[s][t]) for s, t in both)
    out["cache_vs_lake"] = {"tokens_in_journal": len(toks), "tokens_in_cache": sum(1 for s in toks if cc.get(s)), "tokens_in_lake": len(lk),
                            "pairs_compared": len(both), "pairs_equal": int(eq), "share_equal": eq / len(both) if both else None,
                            "lake_tokens": sorted(lk)}
    out["checks"]["cache_equals_lake"] = bool(both) and eq / len(both) >= 0.999
    C.save("premise_comparator.json", out)
    return out


def comparator_tf() -> dict:
    out: dict = {"checks": {}}
    # COSTSESS's TradFi stop-leg arm (SPYUSDT kept, as published): rebuild against data/research/costsess/cost_sess.json
    pub = json.loads((C.ROOT / "data" / "research" / "costsess" / "cost_sess.json").read_text(encoding="utf-8"))["arms"]["tradfi_stop_legs"]
    S = TF.stop_rows(keep_spy=True)
    reb = {}
    for p in ("A", "B", "all"):
        g = S if p == "all" else S.filter(pl.col("part") == p)
        t = TF.perp_table(g)
        lr = t["lr"].to_numpy()
        reb[p] = {"symbols": t.height, "median_ratio": float(np.exp(np.median(lr))), "share_gt": float((lr > 0).mean()),
                  "spy_in_table": "SPYUSDT" in t["symbol"].to_list(),
                  "pooled": {s: {"n": int(x.height), "p90": float(x["slip"].quantile(0.9))}
                             for s in ("cash", "off") for x in [g.with_columns(TF.cash_off(pl.col("sess4")).alias("co")).filter(pl.col("co") == s)]}}
    out["costsess_rebuild"] = {"published": pub, "rebuilt": reb}
    ok = all(reb[p]["symbols"] == pub[p]["symbols"] and abs(reb[p]["median_ratio"] - pub[p]["median_ratio_p90_cash_over_off"]) < 1e-9
             and abs(reb[p]["share_gt"] - pub[p]["share_cash_gt_off"]) < 1e-12
             and all(reb[p]["pooled"][s]["n"] == pub[p]["pooled"][s]["n"] and abs(reb[p]["pooled"][s]["p90"] - pub[p]["pooled"][s]["p90"]) < 1e-9
                     for s in ("cash", "off")) for p in ("A", "B", "all"))
    out["checks"]["costsess_stop_arm_rebuilt"] = bool(ok)
    # sessions: costaud.premise.session_of vs tfrisk.common.session_of on every trigger time
    from ai_trader.research.tfrisk.common import session_of as tf_sess

    tt = np.unique(S["t"].to_numpy())
    a = dict(zip(S["t"].to_list(), S["sess4"].to_list(), strict=False))
    b = tf_sess(tt)
    agree = float(np.mean([a[int(t)] == str(x) for t, x in zip(tt, b, strict=True)]))
    out["sessions"] = {"trigger_times": int(len(tt)), "costaud_vs_tfrisk_agree": agree}
    out["checks"]["sessions_agree"] = agree == 1.0
    out["spy_rows"] = {"rows": int(S.filter(pl.col("symbol") == "SPYUSDT").height),
                       "in_A_table": reb["A"]["spy_in_table"], "in_B_table": reb["B"]["spy_in_table"]}
    # the frozen function itself (costsess.sess.stop_leg_arm), as a second route
    from ai_trader.research.costsess.sess import stop_leg_arm

    del S, a, b, tt, g, t
    gc.collect()
    fz = stop_leg_arm()
    out["checks"]["costsess_function_equal"] = all(abs(fz[p]["median_ratio_p90_cash_over_off"] - pub[p]["median_ratio_p90_cash_over_off"]) < 1e-12
                                                  and fz[p]["symbols"] == pub[p]["symbols"] for p in ("A", "B", "all"))
    C.save("premise_comparator_tf.json", out)
    return out


# ============================================================================================ (c) counts / mechanics
def counts() -> dict:
    out: dict = {"checks": {}}
    rows = XV.all_lines()
    lines = XV.first_lines(rows)
    toks, cc = _closes_window(lines)
    T = XV.token_lines(lines)
    # presence of closes only (no band comparison): which token-windows would be scored
    T = XV.realised(T, cc).with_columns(pl.Series("part", XV.part_of(T["S"].to_numpy())))
    xs = {}
    for p in ("A", "B"):
        g = T.filter(pl.col("part") == p)
        xs[p] = {"lines": int(g["id"].n_unique()), "lines_pinned": int(g.filter(pl.col("pinned"))["id"].n_unique()),
                 "lines_unpinned": int(g.filter(~pl.col("pinned"))["id"].n_unique()),
                 "token_lines": g.height, "token_lines_pinned": int(g["pinned"].sum()),
                 "scorable_1h_pinned": int(g.filter(pl.col("pinned") & pl.col("r1").is_not_nan()).height),
                 "scorable_1h_unpinned": int(g.filter(~pl.col("pinned") & pl.col("r1").is_not_nan()).height),
                 "scorable_4h_pinned": int(g.filter(pl.col("pinned") & pl.col("r4").is_not_nan()).height),
                 "days": int((g["S"] // C.DAY).n_unique()), "days_pinned": int((g.filter(pl.col("pinned"))["S"] // C.DAY).n_unique()),
                 "origins24_pinned": int(g.filter(pl.col("pinned") & ((pl.col("S") // C.H1) % 24 == 0))["id"].n_unique()),
                 "tokens": int(g["sym"].n_unique()), "tokens_per_line_median": float(g.group_by("id").len()["len"].median()),
                 "missing_close_1h_pinned": int(g.filter(pl.col("pinned") & pl.col("r1").is_nan()).height)}
    out["xs"] = xs
    out["xs_lag_min"] = XV.pin_check(rows)["as_of_minus_S_min"]
    st = XV.stale_rows(lines, cc, C.XS_A[0], C.XS_END - C.H1 + 1)
    st = st.with_columns(pl.Series("part", XV.part_of(st["H"].to_numpy())))
    out["stale_arm"] = {p: {"hours": int(st.filter(pl.col("part") == p)["H"].n_unique()),
                            "stale_hours": int(st.filter((pl.col("part") == p) & pl.col("stale"))["H"].n_unique()),
                            "stale_token_rows_scorable": int(st.filter((pl.col("part") == p) & pl.col("stale") & pl.col("r1").is_not_nan()).height),
                            "age_min_median_stale": float(st.filter((pl.col("part") == p) & pl.col("stale"))["age_min"].median() or 0)}
                        for p in ("A", "B")}
    out["checks"]["xs_parts_reachable"] = all(xs[p]["scorable_1h_pinned"] >= 3000 and xs[p]["days_pinned"] >= 15 for p in ("A", "B"))
    # TradFi stop rows (SPYUSDT dropped): counts by part and session, perps passing the n filter, by symbol type
    S = TF.stop_rows()
    S = S.with_columns(TF.cash_off(pl.col("sess4")).alias("co"))
    tf = {}
    for p in ("A", "B"):
        g = S.filter(pl.col("part") == p)
        a = g.group_by("symbol", "co").len()
        c = a.filter(pl.col("co") == "cash").join(a.filter(pl.col("co") == "off"), on="symbol", suffix="_off")
        ok = c.filter((pl.col("len") >= TF.MIN_N) & (pl.col("len_off") >= TF.MIN_N))
        ty = g.select("symbol", "stype").unique("symbol")
        tf[p] = {"rows": g.height, "by_session4": dict(g.group_by("sess4").len().sort("sess4").iter_rows()),
                 "perps_any": int(g["symbol"].n_unique()), "perps_n_ok": ok.height,
                 "perps_n_ok_by_type": dict(ok.join(ty, on="symbol").group_by("stype").len().sort("stype").iter_rows()),
                 "cash_rows_per_ok_perp_median": float(ok["len"].median()) if ok.height else None,
                 "days": int(g["day"].n_unique()), "cash_days": int(g.filter(pl.col("co") == "cash")["day"].n_unique()),
                 "dedup_rows": TF.dedup(g).height}
    out["tf"] = tf
    out["checks"]["tf_parts_reachable"] = all(tf[p]["perps_n_ok"] >= 10 for p in ("A", "B"))
    C.save("premise_counts.json", out)
    return out


# ============================================================================================ (d) metric sanity
def sanity() -> dict:
    out: dict = {"checks": {}}
    d = np.repeat(np.arange(20), 50)
    z, o = np.zeros(1000), np.ones(1000)
    r0, r1, re = ST.xs_rule(z, d), ST.xs_rule(o, d), ST.xs_rule(np.array([]), np.array([]))
    out["xs_all_zero"], out["xs_all_one"], out["xs_empty"] = r0, r1, re
    out["checks"]["xs_extremes"] = r0["pass"] and not r0["fail"] and r1["fail"] and not r1["pass"] and re["e"] is None and not re["pass"]
    rng = np.random.default_rng(1)
    y = (rng.random(1000) < 0.10).astype(float)
    rc = ST.xs_rule(y, d)
    out["xs_nominal"] = rc
    out["checks"]["xs_nominal_not_pass"] = not rc["pass"]
    t0 = ST.ratio_rule(np.full(20, math.log(2.0)))
    t1 = ST.ratio_rule(np.zeros(20))
    t2 = ST.ratio_rule(np.array([0.1, 0.2]))
    out["tf_const_2"], out["tf_zero"], out["tf_small"] = t0, t1, t2
    out["checks"]["tf_extremes"] = t0["pass"] and not t0["fail"] and t1["fail"] and not t1["pass"] and t2["ratio"] is None
    # quantile-zero guard: a perp whose cash quantile is 0 leaves the table (no log 0)
    S = pl.DataFrame({"symbol": ["X"] * 120 + ["Y"] * 120, "sess4": (["us_cash"] * 60 + ["weekend"] * 60) * 2,
                      "slip": [0.0] * 120 + [5.0] * 60 + [2.5] * 60})
    t = TF.perp_table(S)
    out["tf_zero_quantile_table"] = t.to_dicts()
    out["checks"]["tf_zero_quantile_dropped"] = t["symbol"].to_list() == ["Y"] and abs(t["lr"][0] - math.log(2.0)) < 1e-12
    out["checks"]["both_parts_logic"] = (ST.both_parts(True, False, True, False)[2] == "supports" and ST.both_parts(True, False, False, True)[2] == "inconclusive"
                                         and ST.both_parts(False, True, False, True)[2] == "contradicts")
    C.save("premise_sanity.json", out)
    return out


# ============================================================================================ (e) power (placebos)
def power() -> dict:
    out: dict = {"checks": {}}
    from ai_trader.research.sigaud.data import placebo_exceed

    rows = XV.all_lines()
    lines = XV.first_lines(rows)
    toks0 = sorted(set(lines[0]["tokens"]) - C.EXCLUDED)
    lo, hi = C.ms(2026, 10, 25), C.XS_A[0]                          # 22 pre-journal days, trailing 30-day q90 placebo
    cc = XV.cache_closes(toks0, lo - 31 * C.DAY, hi + C.H1)
    P = placebo_exceed(cc, lo, hi, h=1, look_d=30)
    se_p = ST.cluster_se_mean(P["day"].to_numpy(), P["y"].to_numpy())
    e_p = float(P["y"].mean())
    cnt = C.load("premise_counts.json")["xs"]
    xs = {"placebo": {"tokens": len(toks0), "rows": P.height, "days": int(P["day"].n_unique()), "share": e_p, "se_cluster": se_p,
                      "window": [C.iso(lo), C.iso(hi)]}}
    pw = {}
    for p in ("A", "B"):
        days = cnt[p]["days_pinned"]
        se_t = se_p * math.sqrt(P["day"].n_unique() / days)
        pw[p] = {"days": days, "se_at_0.10": se_t}
        for e in (0.05, 0.06):
            se_e = se_t * math.sqrt(e * (1 - e) / (e_p * (1 - e_p)))
            pw[p][f"power_at_{e}"] = ST.power_xs(e, se_e)
    xs["parts"] = pw
    xs["power_both_at_0.06"] = pw["A"]["power_at_0.06"] * pw["B"]["power_at_0.06"]
    xs["power_both_at_0.05"] = pw["A"]["power_at_0.05"] * pw["B"]["power_at_0.05"]
    out["xs"] = xs
    # TradFi: pseudo-sessions inside off-hours only (no cash slip read): per perp, random off-hours UTC days are assigned to a
    # pseudo-cash cell until it holds the perp's cash row count; the rest is pseudo-off; median ln ratio over the perps that
    # pass the filters; 200 draws give the null SE of the median.
    S = TF.stop_rows().with_columns(TF.cash_off(pl.col("sess4")).alias("co"))
    rng = np.random.default_rng(C.SEED)
    tf = {}
    for p in ("A", "B"):
        g = S.filter(pl.col("part") == p)
        ncash = dict(g.filter(pl.col("co") == "cash").group_by("symbol").len().iter_rows())
        off = g.filter(pl.col("co") == "off")
        cells = {}
        for (s,), x in off.group_by("symbol"):
            if ncash.get(s, 0) < TF.MIN_N:
                continue
            dd = x["day"].to_numpy()
            u, inv = np.unique(dd, return_inverse=True)
            cells[s] = (x["slip"].to_numpy(), inv, len(u), ncash[s])
        meds = []
        for _ in range(200):
            lr = []
            for s, (v, inv, nd, nc) in cells.items():
                order = rng.permutation(nd)
                cnts = np.bincount(inv, minlength=nd)[order]
                k = int(np.searchsorted(np.cumsum(cnts), nc)) + 1
                pick = np.zeros(nd, bool)
                pick[order[:k]] = True
                a, b = v[pick[inv]], v[~pick[inv]]
                if len(a) >= TF.MIN_N and len(b) >= TF.MIN_N:
                    qa, qb = np.quantile(a, 0.9, method="nearest"), np.quantile(b, 0.9, method="nearest")
                    if qa > 0 and qb > 0:
                        lr.append(math.log(qa / qb))
            if len(lr) >= 5:
                meds.append(float(np.median(lr)))
        se = float(np.std(meds, ddof=1)) if len(meds) > 2 else None
        tf[p] = {"perps": len(cells), "draws": len(meds), "null_median_lr_mean": float(np.mean(meds)) if meds else None, "se_median_lr": se}
        if se:
            for r in (1.5, 2.0, 2.33):
                tf[p][f"power_at_{r}"] = ST.power_ratio(r, se)
    tf["power_both_at_1.5"] = (tf["A"].get("power_at_1.5") or 0) * (tf["B"].get("power_at_1.5") or 0)
    tf["power_both_at_2.0"] = (tf["A"].get("power_at_2.0") or 0) * (tf["B"].get("power_at_2.0") or 0)
    out["tf"] = tf
    out["checks"]["xs_power_computed"] = se_p is not None
    out["checks"]["tf_power_computed"] = all(tf[p]["se_median_lr"] is not None for p in ("A", "B"))
    C.save("premise_power.json", out)
    return out


# ============================================================================== pins and the later read's feed (IP-1)
def pins() -> dict:
    """sha256 of every source MEC-TFSTOPSLIP-SESS-L depends on (copied into later.PINS before registration), the COSTAUD
    constants it freezes, and whether flow_3s still carries the TradFi perps (the 2026-12-29 partition; counts only)."""
    from datetime import datetime as _dt

    from ai_trader.research.lateread2.frozen import day_symbols_asof
    from ai_trader.research.untested2.flow3s import DayPart

    from . import later as LT

    out: dict = {"checks": {}}
    out["pins"] = LT.pins()
    out["consts_now"] = {k: list(v) if isinstance(v, tuple) else v for k, v in LT.consts_now().items()}
    out["checks"]["consts_equal"] = LT.consts_now() == LT.CONSTS
    out["checks"]["pins_recorded_in_later"] = LT.PINS == out["pins"]
    now = _dt.now(C.dt(0).tzinfo)
    tf = LT.tradfi_symbols(now)
    lk = C.lake()
    part = DayPart(lk, C.dt(C.ms(2026, 12, 29)), "linear")
    have = set(day_symbols_asof(part, now)) if part.exists() else set()
    out["feed"] = {"tradfi_symbols_now": len(tf), "in_flow3s_2026_12_29": len(set(tf) & have), "flow3s_symbols_2026_12_29": len(have)}
    out["checks"]["feed_tradfi_in_flow3s"] = len(set(tf) & have) >= 20
    C.save("premise_pins.json", out)
    return out


STEPS = {"comparator": comparator, "comparator_tf": comparator_tf, "counts": counts, "sanity": sanity, "power": power, "pins": pins}

if __name__ == "__main__":
    for step in (sys.argv[1:] or list(STEPS)):
        r = STEPS[step]()
        C.log(step, json.dumps(C.jsonable(r.get("checks", {}))))
