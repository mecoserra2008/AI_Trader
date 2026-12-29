"""D-MARKSTOP-P: the premise step (charter v3 PS-1), run and committed BEFORE the registration. Counts and mechanics only;
the pilots print standard errors and counts, never a test-window outcome.

  comparator  the live stop trigger (settings.yaml / risk.yaml / crates, with file:line)
  repro       H-MEC-WICK (REPL-2b res_wick.json, crypto +1h, Parts A / B) and H-MEC-MARK (READAUD mark.json shares) rebuilt
  proxy       markk 1m mark -> 1h = lake 1h mark bars; the 3 s extract -> 1h = lake 1h last bars (25 coins; the 3 x 3 spec)
  counts      positions / units after every exclusion (AUD-TRIG-NET, MEC-MARKLAG, REP-WICK-1M, MEC-MARKTF), MAE trades,
              mstape events
  pilot       October 2026 (outside every test window): hour-resolution AUD-TRIG-NET SE per geometry; MEC-MAE-MARK SE on
              lake 1h mark (exact extremes); MEC-MARKTF SE at hour resolution
  sanity      the registered statistics on synthetic extremes (empty sample, zero denominators, constant data)

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name markstop_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.markstop.premise <part>
"""

from __future__ import annotations

import gc
import json
import re
import sys

import numpy as np
import polars as pl

from ai_trader.research.markstop import common as C


def _save(part: str, checks: dict, counts: dict) -> dict:
    out = {"part": part, "checks": checks, "pass": all(bool(v) for v in checks.values()), "counts": counts}
    C.save(f"premise_{part}.json", out)
    return out


# ============================================================================ comparator
def part_comparator() -> dict:
    import yaml

    def line_of(path, pat):
        for i, ln in enumerate((C.ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
            if re.search(pat, ln):
                return i, ln.strip()
        return None, None
    s = yaml.safe_load((C.ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    r = yaml.safe_load((C.ROOT / "config/risk.yaml").read_text(encoding="utf-8"))

    def find(d, key):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == key:
                    yield v
                yield from find(v, key)
    cites = {"settings.yaml stop": line_of("config/settings.yaml", r"^\s*stop_trigger_by:"),
             "settings.yaml tp": line_of("config/settings.yaml", r"^\s*tp_trigger_by:"),
             "risk.yaml live_small stop": line_of("config/risk.yaml", r"^\s*stop_trigger_by:"),
             "scalp_kava.yaml stop": line_of("config/scalp_kava.yaml", r"^\s*stop_trigger_by:"),
             "at-exec bybit.rs entry slTriggerBy": line_of("crates/at-exec/src/bybit.rs", r"sl_trigger_by: self.stop_trigger_by"),
             "at-exec bybit.rs set_stop": line_of("crates/at-exec/src/bybit.rs", r"set_trading_stop\(symbol"),
             "at-bybit trading.rs set_trading_stop": line_of("crates/at-bybit/src/trading.rs", r"body\[\"slTriggerBy\"\]"),
             "atx live.rs per-trade override": line_of("crates/atx/src/live.rs", r"let trig = if x.stop_trigger_by.is_empty"),
             "at-risk live.rs validation": line_of("crates/at-risk/src/live.rs", r"ensure!\(matches!\(self.stop_trigger_by")}
    vals = {"settings": list(find(s, "stop_trigger_by")), "settings_tp": list(find(s, "tp_trigger_by")), "risk": list(find(r, "stop_trigger_by"))}
    checks = {"settings_mark": vals["settings"] == ["MarkPrice"], "settings_tp_last": vals["settings_tp"] == ["LastPrice"],
              "risk_live_small_mark": vals["risk"] == ["MarkPrice"], "all_cited": all(v[0] for v in cites.values())}
    return _save("comparator", checks, {"values": vals, "cites": {k: {"line": v[0], "text": v[1]} for k, v in cites.items()}})


# ============================================================================ reproductions
def part_repro() -> dict:
    from ai_trader.research.fwdrep import wick as WK
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import mark as M
    from ai_trader.research.repl2b import common as RC2
    from ai_trader.research.repl2b import wick as W

    # H-MEC-MARK: readaud.mark.build at READAUD's LAKE_AS_OF; crypto shares per part = mark.json
    df = M.build()
    pub = json.loads((C.ROOT / "data/research/readaud/mark.json").read_text(encoding="utf-8"))
    mm = {}
    for part, (lo, hi) in (("A", M.PART_A), ("B", M.PART_B)):
        x = df.filter((pl.col("cls") == "crypto") & (pl.col("t") >= RC.ms(lo)) & (pl.col("t") < RC.ms(hi)))
        got = {"units": x.height, "share": float(x["dis"].mean()), "last_only": int(((x["fm"] == 0) & (x["fl"] > 0)).sum()),
               "mark_only": int(((x["fl"] == 0) & (x["fm"] > 0)).sum())}
        p = pub["crypto"][part]
        mm[part] = {"got": got, "pub": {k: p[k] for k in ("units", "share", "last_only", "mark_only")},
                    "exact": got["units"] == p["units"] and abs(got["share"] - p["share"]) < 1e-12 and got["last_only"] == p["last_only"]
                    and got["mark_only"] == p["mark_only"]}
    del df
    gc.collect()
    # H-MEC-WICK: REPL-2b's units at its AS_OF, wick parts (crypto, +1h) = res_wick.json
    units, _ = WK.build_window(W.AS_OF, RC2.utc(2026, 9, 20), RC2.utc(2026, 10, 1))
    crypto = sorted(units.filter(pl.col("cls") == "crypto")["symbol"].unique().to_list())
    from ai_trader.research.fwdrep import common as FC
    got = WK.wick_parts(units, crypto, {"A": W.PART_A, "B": (W.PART_B0, FC.JAN1)})
    pubw = json.loads((C.ROOT / "data/research/repl2b/res_wick.json").read_text(encoding="utf-8"))["crypto"]
    keys = ("n_last_only", "n_both", "days", "p_last_only", "p_both", "delta", "lb95", "ub95", "p_reg", "p_opp", "se_analytic", "z_analytic", "p_analytic")
    wk = {}
    for p in ("A", "B"):
        diffs = {k: (abs(float(got[p][k]) - float(pubw[p]["plus1h"][k])) if got[p].get(k) is not None and pubw[p]["plus1h"].get(k) is not None else None) for k in keys}
        wk[p] = {"got": {k: got[p].get(k) for k in keys}, "max_abs_diff": max(v for v in diffs.values() if v is not None),
                 "exact": all(v is not None and v < 1e-9 for v in diffs.values())}
    checks = {"mec_mark_A": mm["A"]["exact"], "mec_mark_B": mm["B"]["exact"], "mec_wick_A": wk["A"]["exact"], "mec_wick_B": wk["B"]["exact"]}
    return _save("repro", checks, {"mec_mark": mm, "mec_wick": wk})


# ============================================================================ proxies
def part_proxy() -> dict:
    from ai_trader.research.readaud import common as RC

    syms = C.coins()
    mark1h = RC.lake_bars("mark", syms, C.MARK0, as_of=C.AS_OF)
    last1h = RC.lake_bars("last", syms, C.DAY0, as_of=C.AS_OF)
    res = {}
    spec = {("BTCUSDT", "2026-11-10"), ("BTCUSDT", "2026-12-05"), ("BTCUSDT", "2026-12-20"), ("SOLUSDT", "2026-11-10"),
            ("SOLUSDT", "2026-12-05"), ("SOLUSDT", "2026-12-20"), ("XAUUSDT", "2026-11-10"), ("XAUUSDT", "2026-12-05"), ("XAUUSDT", "2026-12-20")}
    spec_ok = {}
    for s in syms:
        mk = pl.read_parquet(C.MARKK / f"{s}.parquet").with_columns((pl.col("ts") // C.H1 * C.H1).alias("h"))
        agg = mk.group_by("h").agg(pl.len().alias("n"), pl.col("high").max().alias("mh"), pl.col("low").min().alias("ml"),
                                   pl.col("close").sort_by("ts").last().alias("mc"), pl.col("open").sort_by("ts").first().alias("mo")).filter(pl.col("n") == 60)
        lk = mark1h.filter(pl.col("symbol") == s).select(pl.col("event_ts").dt.epoch("ms").alias("h"), "open", "high", "low", "close")
        j = agg.join(lk, on="h", how="inner")
        rel = lambda a, b: ((pl.col(a) - pl.col(b)).abs() / pl.col(b))  # noqa: E731
        j = j.with_columns(rel("mh", "high").alias("dh"), rel("ml", "low").alias("dl"), rel("mc", "close").alias("dc"), rel("mo", "open").alias("do"))
        eq = (j["dh"] < 1e-9) & (j["dl"] < 1e-9) & (j["dc"] < 1e-9) & (j["do"] < 1e-9)
        x3 = C.x3_frame(s)
        xh = x3.select((pl.col("ms") // C.H1 * C.H1).alias("hr"), pl.col("h").alias("hi"), "l", "c", "ms").group_by("hr").agg(
            pl.len().alias("n"), pl.col("hi").max().alias("xh"), pl.col("l").min().alias("xl"), pl.col("c").sort_by("ms").last().alias("xc"))
        ll = last1h.filter(pl.col("symbol") == s).select(pl.col("event_ts").dt.epoch("ms").alias("hr"), "high", "low", "close")
        k = xh.filter(pl.col("n") >= 1100).join(ll, on="hr", how="inner").with_columns(
            ((pl.col("xh") - pl.col("high")) / pl.col("high") * 1e4).alias("dh_bp"), ((pl.col("xl") - pl.col("low")) / pl.col("low") * 1e4).alias("dl_bp"),
            ((pl.col("xc") - pl.col("close")) / pl.col("close") * 1e4).alias("dc_bp"))
        res[s] = {"mark_hours": j.height, "mark_equal_share": float(eq.mean()) if j.height else None,
                  "mark_max_rel": float(j.select(pl.max_horizontal("dh", "dl", "dc", "do").max()).item()) if j.height else None,
                  "last_hours": k.height,
                  "last_hl_equal_share": float(((k["dh_bp"].abs() < 1e-6) & (k["dl_bp"].abs() < 1e-6)).mean()) if k.height else None,
                  "last_inside_share": float(((k["dh_bp"] <= 1e-6) & (k["dl_bp"] >= -1e-6)).mean()) if k.height else None,
                  "last_close_equal_share": float((k["dc_bp"].abs() < 1e-6).mean()) if k.height else None,
                  "last_abs_bp_p99": float(k.select(pl.max_horizontal(pl.col("dh_bp").abs(), pl.col("dl_bp").abs())).quantile(0.99).item()) if k.height else None}
        for (sy, d) in spec:
            if sy != s:
                continue
            d0 = C.ms(C.utc(int(d[:4]), int(d[5:7]), int(d[8:10])))
            jj = j.filter((pl.col("h") >= d0) & (pl.col("h") < d0 + C.DAY))
            e2 = (jj["dh"] < 1e-9) & (jj["dl"] < 1e-9) & (jj["dc"] < 1e-9) & (jj["do"] < 1e-9)
            spec_ok[f"{sy} {d}"] = {"hours": jj.height, "all_equal": bool(jj.height == 24 and e2.all())}
        del mk, agg, x3, xh, k, j
    checks = {"spec_3x3_mark_1h_exact": all(v["all_equal"] for v in spec_ok.values()),
              "mark_equal_share_ge_0.99_all": all((v["mark_equal_share"] or 0) >= 0.99 for v in res.values())}
    return _save("proxy", checks, {"spec": spec_ok, "per_coin": res})


# ============================================================================ counts (no outcome is computed or saved)
def part_counts() -> dict:
    from ai_trader.research.markstop import mae as MA
    from ai_trader.research.markstop import rpi as RP
    from ai_trader.research.markstop import units as U

    bars = C.lake_last_1h(C.coins(), C.utc(2026, 10, 1))
    trig, lag, wick, excl = {}, {}, {}, {}
    for s in C.coins():
        cn = U.Coin(s, bars)
        tp, ex = U.trig_positions(cn)
        excl[s] = ex
        tp = tp.with_columns(pl.Series("part", C.part_of(tp["t"].to_numpy())))
        trig[s] = {g: {p: {r["status"]: r["len"] for r in tp.filter((pl.col("geom") == g) & (pl.col("part") == p)).group_by("status").len().to_dicts()}
                       for p in ("A", "B")} for g, _, _ in U.TRIG_GEOMS}
        lu = U.lag_units(cn)
        lu = lu.with_columns(pl.Series("part", C.part_of(lu["t"].to_numpy())))
        lag[s] = {p: {r["status"]: r["len"] for r in lu.filter(pl.col("part") == p).group_by("status").len().to_dicts()} for p in ("A", "B")}
        wu = U.wick_units(cn)
        wick[s + "_status"] = {r["status"]: r["len"] for r in wu.group_by("status").len().to_dicts()}
        wu = wu.filter(pl.col("outcome_ok"))
        wick[s] = {p: {ct: int(((wu["ctype"] == ct) & (pl.Series(C.part_of(wu["t_cross"].to_numpy())) == p)).sum())
                       for ct in ("last_only", "both", "next_minute", "mark_first")} for p in ("A", "B")}
        if s in C.TRADFI:
            cash = U.us_cash(wu["t_cross"].to_numpy())
            wick[s]["cash_units"] = int(cash[wu["ctype"].is_in(["last_only", "both"]).to_numpy()].sum())
            wick[s]["off_units"] = int((~cash)[wu["ctype"].is_in(["last_only", "both"]).to_numpy()].sum())
        cn.free()
        del cn, tp, lu, wu
        gc.collect()
        print(s, trig[s], lag[s], flush=True)
    tr, info = MA.trades(MA.AS_OF_MAE, MA.START)
    lastb = C.lake_last_1h(C.crypto(), C.utc(2026, 10, 25))
    mt = MA.mae_table(tr, lastb, "markk")
    el = MA.eligible(mt)
    mae = {"trades": tr.height, "winners": int((tr["R"] > 0).sum()), "eligible": el.height,
           "eligible_by_part": {p: int((pl.Series(C.part_of(el["entry_ms"].to_numpy())) == p).sum()) for p in ("A", "B")},
           "excluded_floor": int(((mt["R"] > 0) & (mt["mae_last"] < MA.FLOOR_R)).sum()),
           "incomplete": int(((mt["n_last_bars"] != mt["need_last"]) | (mt["n_mark_bars"] != mt["need_mark"])).sum()), "stream": info}
    ev = RP.events()
    cl = RP.classify(ev)
    rp = {"events": ev.height, "found": int(ev["found"].sum()), "symbols": ev["symbol"].n_unique(),
          "rpi_total": int(cl["rpi"].sum()), "rpi_share_total": float(cl["rpi"].mean()),
          "by_ctype_part": {p: {ct: int(((cl["ctype"] == ct) & (pl.Series(C.part_of(cl["ms_j"].to_numpy())) == p)).sum())
                                for ct in ("last_only", "both", "next_minute", "mark_first")} for p in ("A", "B")},
          "tradfi_events": int(cl["symbol"].is_in(list(C.TRADFI)).sum()), "tiers": cl.group_by("tier").len().sort("tier").to_dicts()}
    def tot(g, p, st):
        return sum(v[g][p].get(st, 0) for v in trig.values())
    sts = ("none", "ok", "last_unlocated", "last_missed", "mark_fill_missing")
    counts = {"trig_positions_total": {g: {p: {st: tot(g, p, st) for st in sts} for p in ("A", "B")} for g, _, _ in U.TRIG_GEOMS},
              "trig": trig, "exclusions": excl, "lag_units": lag, "wick_units": wick, "mae": mae, "rpi": rp}
    checks = {"trig_ok_nonempty": all(v[p]["ok"] > 0 for v in counts["trig_positions_total"].values() for p in ("A", "B")),
              "c4_equals_c1": all(e["c4_vs_c1_mismatch"] == 0 for e in excl.values())}
    return _save("counts", checks, counts)


# ============================================================================ pilots (October 2026, outside every window)
def part_pilot() -> dict:
    from ai_trader.research.markstop import mae as MA
    from ai_trader.research.markstop import units as U
    from ai_trader.research.readaud import common as RC

    syms = C.coins()
    last = RC.lake_bars("last", syms, C.utc(2026, 9, 20), as_of=C.AS_OF, end=C.utc(2026, 11, 7))
    mark = RC.lake_bars("mark", syms, C.utc(2026, 10, 1), as_of=C.AS_OF, end=C.utc(2026, 11, 7))
    T0, T1 = C.ms(C.utc(2026, 10, 8)), C.ms(C.utc(2026, 11, 6))
    rows = {g: [] for g, _, _ in U.TRIG_GEOMS}
    tf_units = []
    for s in syms:
        lb = last.filter(pl.col("symbol") == s)
        mb = mark.filter(pl.col("symbol") == s)
        if lb.height < 400 or mb.height < 400:
            continue
        cms, cl, s1 = C.sigma1h_at(lb)
        c4ms, _, s4 = C.sigma4h(s)
        t_l = lb["event_ts"].dt.epoch("ms").to_numpy()
        base = int(t_l.min())
        n = len(cms)
        lo_l, hi_l, op_l = (np.full(n, np.nan) for _ in range(3))
        ii = ((t_l - base) // C.H1).astype(int)
        lo_l[ii], hi_l[ii], op_l[ii] = lb["low"].to_numpy(), lb["high"].to_numpy(), lb["open"].to_numpy()
        lo_m, hi_m = np.full(n, np.nan), np.full(n, np.nan)
        tm = mb["event_ts"].dt.epoch("ms").to_numpy()
        jm = ((tm - base) // C.H1).astype(int)
        okm = (jm >= 0) & (jm < n)
        lo_m[jm[okm]], hi_m[jm[okm]] = mb["low"].to_numpy()[okm], mb["high"].to_numpy()[okm]
        ent = np.where((cms >= T0) & (cms <= T1) & (cms % C.H4 == 0))[0]
        for i in ent:
            if i + 24 >= n:
                continue
            seg = slice(i + 1, i + 25)
            if not (np.isfinite(lo_l[seg]).all() and np.isfinite(lo_m[seg]).all() and np.isfinite(cl[i + 24])):
                continue
            k4 = np.searchsorted(c4ms, cms[i], side="right") - 1
            for g, k, unit in U.TRIG_GEOMS:
                sg = s4[k4] if unit == "4h" else s1[i]
                if not (np.isfinite(sg) and sg > 0):
                    continue
                for side in (1, -1):
                    E = cl[i]
                    L = E * np.exp(-side * k * sg)
                    hitl = (lo_l[seg] <= L) if side > 0 else (hi_l[seg] >= L)
                    hitm = (lo_m[seg] <= L) if side > 0 else (hi_m[seg] >= L)
                    X = cl[i + 24]
                    if hitl.any():
                        j = i + 1 + int(hitl.argmax())
                        gap = (op_l[j] < L) if side > 0 else (op_l[j] > L)
                        fl = op_l[j] if gap else L
                    else:
                        fl = X
                    fm = cl[i + 1 + int(hitm.argmax())] if hitm.any() else X
                    d = side * (np.log(fm / E) - np.log(fl / E)) / (k * sg)
                    rows[g].append((int(cms[i]), float(d)))
        if s in C.TRADFI:
            for k in U.WICK_KS:
                for i in np.where((cms >= T0) & (cms <= T1))[0]:
                    if i + 24 >= n or not np.isfinite(s1[i]):
                        continue
                    for side in (1, -1):
                        L = cl[i] * np.exp(-side * k * s1[i])
                        seg = slice(i + 1, i + 25)
                        hitl = (lo_l[seg] <= L) if side > 0 else (hi_l[seg] >= L)
                        hitm = (lo_m[seg] <= L) if side > 0 else (hi_m[seg] >= L)
                        if not hitl.any():
                            continue
                        jl = int(hitl.argmax())
                        jm_ = int(hitm.argmax()) if hitm.any() else 10**6
                        if jm_ < jl:
                            continue
                        tf_units.append((int(cms[i] + jl * C.H1), jm_ > jl))
    se = {}
    for g, r in rows.items():
        a = np.array(r)
        cr = C.cr1_mean(a[:, 1], C.cluster_ids(a[:, 0]))
        se[g] = {"n": cr["n"], "days": cr["G"], "se_cr1": cr["se"], "nonzero_share": float((a[:, 1] != 0).mean()),
                 "sd": float(a[:, 1].std(ddof=1))}
    tf = np.array(tf_units) if tf_units else np.zeros((0, 2))
    cash = U.us_cash(tf[:, 0].astype(np.int64)) if len(tf) else np.zeros(0, bool)
    from ai_trader.research.markstop import rpi as RP
    tfr = RP.ratio_test(tf[~cash, 1].astype(bool), C.cluster_ids(tf[~cash, 0]), tf[cash, 1].astype(bool), C.cluster_ids(tf[cash, 0])) if len(tf) else {}
    tfse = {"n_off": int((~cash).sum()), "n_cash": int(cash.sum()), "se_log_ratio": tfr.get("se_log_ratio"), "days": tfr.get("days")}
    # MEC-MAE-MARK pilot: October trades, lake 1h mark (exact extremes)
    tr, info = MA.trades(C.utc(2026, 11, 1), C.utc(2026, 10, 2))
    lastb = RC.lake_bars("last", C.crypto(), C.utc(2026, 9, 25), as_of=C.AS_OF, end=C.utc(2026, 11, 2))
    mt = MA.mae_table(tr, lastb, "lake1h", mark)
    el = MA.eligible(mt)
    mt_res = MA.median_test(el["ratio"].to_numpy(), el["entry_ms"].to_numpy()) if el.height >= 20 else {"n": el.height}
    mae_se = {"trades": tr.height, "eligible": el.height, "se_boot_median": mt_res.get("se_boot"), "days": mt_res.get("days"),
              "se_share_cr1": mt_res.get("se_share_cr1")}
    counts = {"trig_net_hourly": se, "marktf_hourly": tfse, "mae_lake1h": mae_se,
              "note": "pilot outputs are standard errors and counts only; no mean, median, share or ratio is printed"}
    return _save("pilot", {"pilot_ran": True}, counts)


# ============================================================================ metric sanity
def part_sanity() -> dict:
    from ai_trader.research.markstop import mae as MA
    from ai_trader.research.markstop import rpi as RP

    rng = np.random.default_rng(1)
    t = (np.arange(200) * C.H1).astype(np.int64)
    ck = {}
    ck["mean_empty_short"] = C.mean_test(np.zeros(5), t[:5], 0.0, "gt").get("data_short") is True
    z = C.mean_test(np.zeros(200), t, 0.0, "gt")
    ck["mean_constant_zero_finite"] = z["p_reg"] == 1.0 and z["p_analytic"] is None
    y = rng.normal(1.0, 0.1, 200)
    ck["mean_strong_effect"] = C.mean_test(y, t, 0.0, "gt")["p_reg"] < 0.01
    r0 = RP.ratio_test(np.zeros(100, bool), t[:100] // C.DAY, np.zeros(100, bool), t[100:] // C.DAY)
    ck["ratio_zero_over_zero"] = r0.get("p_analytic") is None and np.isnan(r0["ratio"])
    r1 = RP.ratio_test(np.ones(100, bool), t[:100] // C.DAY, np.zeros(100, bool), t[100:] // C.DAY)
    ck["ratio_x_over_zero_inf"] = r1["ratio"] == float("inf") and r1["p_reg"] < 0.01
    ck["ratio_short"] = RP.ratio_test(np.ones(10, bool), t[:10] // C.DAY, np.ones(10, bool), t[:10] // C.DAY).get("data_short") is True
    ck["median_short"] = MA.median_test(np.ones(5), t[:5]).get("data_short") is True
    m = MA.median_test(np.full(100, 0.5), t[:100])
    ck["median_constant"] = m["median"] == 0.5 and m["p_reg"] < 0.01
    ck["holm"] = C.holm({"a": 0.01, "b": 0.04, "c": None}) == {"a": 0.02, "b": 0.04, "c": None}
    return _save("sanity", ck, {})


def gate(parts=("comparator", "repro", "proxy", "counts", "pilot", "sanity")) -> bool:
    """RB-1: the run refuses to start unless every premise part exists and passes."""
    ok = True
    for p in parts:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("pass"):
            print("premise part missing or failed:", p)
            ok = False
    return ok


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "comparator"
    r = globals()[f"part_{part}"]()
    print(json.dumps(C.jsonable({k: r[k] for k in ("part", "checks", "pass")}), indent=1))
